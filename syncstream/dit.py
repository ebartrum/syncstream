"""The camera-conditioned Wan2.1-T2V-1.3B DiT of SyncStream, and the KV cache of its streaming sampler.

Derived from DiffSynth-Studio's Wan implementation (Apache-2.0) and ReCamMaster's camera modules (MIT): every block
adds an encoded camera to its self-attention input (`cam_encoder`) and projects the attention output (`projector`)
before the gated residual. The two views are concatenated along time, [target ; condition], and every block attends
across both.
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

# the latent grid of a 480x832 video; every block broadcasts the camera over it
LATENT_H, LATENT_W = 30, 52


def attention(q, k, v, num_heads):
    if FLASH_ATTN_3_AVAILABLE or FLASH_ATTN_2_AVAILABLE:
        q, k, v = (rearrange(a, "b s (n d) -> b s n d", n=num_heads) for a in (q, k, v))
        x = flash_attn_interface.flash_attn_func(q, k, v) if FLASH_ATTN_3_AVAILABLE else flash_attn.flash_attn_func(q, k, v)
        return rearrange(x, "b s n d -> b s (n d)")
    q, k, v = (rearrange(a, "b s (n d) -> b n s d", n=num_heads) for a in (q, k, v))
    x = F.scaled_dot_product_attention(q, k, v)
    return rearrange(x, "b n s d -> b s (n d)")


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis(dim, end=1024, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)  # complex64


def precompute_freqs_cis_3d(dim, end=1024, theta=10000.0):
    return (precompute_freqs_cis(dim - 2 * (dim // 3), end, theta),
            precompute_freqs_cis(dim // 3, end, theta),
            precompute_freqs_cis(dim // 3, end, theta))


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        return (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(dtype) * self.weight


class KVCache:
    """One self-attention layer's keys (already rotated, so each keeps its own RoPE position) and values for the
    committed chunks of the streaming sampler, one tensor per chunk. The current chunk attends to them and to itself;
    with `commit` set, its keys and values are appended for the chunks that follow.

    `max_chunks` makes it a sliding window: committing beyond it evicts the oldest chunk. `sink_chunks` keeps the
    first chunks for good (an attention sink) and evicts the oldest chunk after them instead. The sink's keys are
    moved, by a further RoPE rotation of their frame axis, to sit right before the oldest kept chunk, so the window
    always reads as one contiguous clip of the trained length, however long the video grows. That rotation needs the
    chunk length and the DiT's RoPE table (`bind`)."""

    def __init__(self, max_chunks=None, sink_chunks=0, chunk=None):
        assert not sink_chunks or (chunk and max_chunks and max_chunks > sink_chunks), \
            "a sink needs the chunk length and a window longer than it"
        self.k, self.v = [], []
        self.commit = False
        self.max_chunks, self.sink_chunks, self.chunk = max_chunks, sink_chunks, chunk
        self.evicted = 0   # chunks dropped since the start: the sink moves up by as many
        self.freqs, self.num_heads = None, None

    def bind(self, freqs, num_heads):
        self.freqs, self.num_heads = freqs, num_heads

    def _keys(self):
        if not (self.sink_chunks and self.evicted):
            return self.k
        f, h, w = self.freqs
        shift = torch.cat([f[self.evicted * self.chunk], h[0], w[0]]).view(1, 1, -1).to(self.k[0].device)
        return [rope_apply(k, shift, self.num_heads) for k in self.k[:self.sink_chunks]] + self.k[self.sink_chunks:]

    def attend(self, k, v):
        k_all, v_all = torch.cat(self._keys() + [k], dim=1), torch.cat(self.v + [v], dim=1)
        if self.commit:
            self.k.append(k)
            self.v.append(v)
            if self.max_chunks is not None and len(self.k) > self.max_chunks:
                self.k.pop(self.sink_chunks)
                self.v.pop(self.sink_chunks)
                self.evicted += 1
        return k_all, v_all


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def forward(self, x, freqs, kv_cache: Optional[KVCache] = None):
        q = rope_apply(self.norm_q(self.q(x)), freqs, self.num_heads)
        k = rope_apply(self.norm_k(self.k(x)), freqs, self.num_heads)
        v = self.v(x)
        if kv_cache is not None:
            k, v = kv_cache.attend(k, v)
        return self.o(attention(q, k, v, self.num_heads))


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

    def forward(self, x, context):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(context))
        v = self.v(context)
        return self.o(attention(q, k, v, self.num_heads))


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_dim, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(dim, num_heads, eps)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)
        # camera conditioning (ReCamMaster)
        self.cam_encoder = nn.Linear(12, dim)
        self.projector = nn.Linear(dim, dim)

    def forward(self, x, context, cam_emb, t_mod, freqs, kv_cache=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device).unsqueeze(1) + t_mod.unsqueeze(1)).chunk(6, dim=2)
        per_frame = lambda y: y.unflatten(1, (1, -1))
        input_x = modulate(per_frame(self.norm1(x)), shift_msa, scale_msa).flatten(1, 2)
        # the per-latent-frame camera, shared by both views (each view is one group of cam_emb.shape[1] latents)
        cam = self.cam_encoder(cam_emb)
        cam = cam.repeat(1, x.shape[1] // (cam.shape[1] * LATENT_H * LATENT_W), 1)
        cam = cam.unsqueeze(2).unsqueeze(3).repeat(1, 1, LATENT_H, LATENT_W, 1)
        input_x = input_x + rearrange(cam, 'b f h w d -> b (f h w) d')
        attn = self.projector(self.self_attn(input_x, freqs, kv_cache))
        x = x + (gate_msa * per_frame(attn)).flatten(1, 2)
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(per_frame(self.norm2(x)), shift_mlp, scale_mlp).flatten(1, 2)
        return x + (gate_mlp * per_frame(self.ffn(input_x))).flatten(1, 2)


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim ** 0.5)

    def forward(self, x, t):
        t = t.unsqueeze(1)
        shift, scale = (self.modulation.to(dtype=t.dtype, device=t.device).unsqueeze(1) + t.unsqueeze(2)).chunk(2, dim=2)
        return (self.head(self.norm(x).unflatten(1, (1, -1)) * (1 + scale) + shift)).flatten(1, 2)


class WanModel(nn.Module):
    """Wan2.1-T2V-1.3B with camera conditioning. The defaults are the 1.3B configuration."""

    def __init__(self, dim=1536, in_dim=16, ffn_dim=8960, out_dim=16, text_dim=4096, freq_dim=256, eps=1e-6,
                 patch_size: Tuple[int, int, int] = (1, 2, 2), num_heads=12, num_layers=30):
        super().__init__()
        self.dim, self.freq_dim, self.patch_size = dim, freq_dim, patch_size
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([DiTBlock(dim, num_heads, ffn_dim, eps) for _ in range(num_layers)])
        self.head = Head(dim, out_dim, patch_size, eps)
        with torch.device("cpu"):   # a plain attribute (not a buffer): real even when the model is built on "meta"
            self.freqs = precompute_freqs_cis_3d(dim // num_heads)

    def rope_freqs(self, frame_ids, f, h, w):
        """Every token's RoPE angles, (f h w, 1, d): latent frame i at position frame_ids[i] (default 0..f-1)."""
        if frame_ids is None:
            frame_ids = torch.arange(f)
        return torch.cat([
            self.freqs[0][frame_ids.cpu()].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1)

    def forward(self, x, timestep, cam_emb, context, frame_ids=None, kv_caches=None):
        """x: (1, 16, F, 60, 104) latents, both views along F; timestep: (1,); cam_emb: (1, F_view, 12), one target
        pose per latent frame of a view; context: (1, 512, 4096) text embedding; frame_ids: each latent frame's RoPE
        position (default 0..F-1); kv_caches: one KVCache per block (streaming sampler)."""
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)
        x = self.patch_embedding(x)
        f, h, w = x.shape[2:]
        assert (h, w) == (LATENT_H, LATENT_W), "SyncStream generates 480x832 video"
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
        freqs = self.rope_freqs(frame_ids, f, h, w).to(x.device)
        for i, block in enumerate(self.blocks):
            kv_cache = kv_caches[i] if kv_caches is not None else None
            if kv_cache is not None:
                kv_cache.bind(self.freqs, block.num_heads)
            x = block(x, context, cam_emb, t_mod, freqs, kv_cache)
        x = self.head(x, t)
        return rearrange(x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)', f=f, h=h, w=w,
                         x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2])
