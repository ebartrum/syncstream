"""SyncStream inference: joint two-view text-to-video (T2MV) and re-angling, with the streaming few-step student or
the bidirectional teacher.

Both models generate the two views as one sequence, [target ; condition], with the target camera given relative to
the static condition camera, one pose per latent frame. In T2MV both views start from noise. In re-angling the
condition view is a given source video, kept clean, and only the target view is generated.

    student   the paper's final model: a causal few-step student that streams the video chunk by chunk (3 latent
              frames, i.e. 12 pixel frames, of both views at a time) through a KV cache of the attention sink plus
              the two most recent chunks, so a video can be any length. 4 steps, no CFG. It has two sets of DiT
              weights: the denoiser, and the context writer that commits each finished chunk to the KV cache (the
              backbone of Self Gradient Forcing Plus).
    teacher   the bidirectional many-step teacher the student is distilled from: up to 81 frames, 50 steps, CFG 5.
"""
import os

import numpy as np
import torch
from tqdm import tqdm

from .dit import KVCache, WanModel
from .scheduler import FlowMatchScheduler
from .text_encoder import Prompter, WanTextEncoder
from .vae import WanVideoVAE

DEFAULT_REPO = "ebartrum/SyncStream"        # the Hugging Face repo of the SyncStream weights
WAN_REPO = "Wan-AI/Wan2.1-T2V-1.3B"         # the umT5 text encoder, its tokenizer and the VAE
# the training stages: the bidirectional teacher, then three stages of the causal few-step student (DMD, then GRPO on a
# pose reward, then a frame-quality DMD stage); "student" is the final one, the SyncStream model of the paper
WEIGHT_FILES = {"student": "syncstream_student.safetensors", "teacher": "syncstream_teacher.safetensors",
                "dmd": "syncstream_dmd.safetensors", "grpo": "syncstream_grpo.safetensors"}
STREAMING = {"student", "dmd", "grpo"}   # the causal few-step students
WRITER_PREFIX = "writer."

# every training clip has 21 latent frames per view (81 pixel frames): the condition view always sits 21 RoPE
# positions after the target, so latents that correspond across the views are 21 positions apart
TRAINED_VIEW_LATENTS = 21
HEIGHT, WIDTH = 480, 832
# the student's streaming sampler: latents per chunk, latents per view in attention (current chunk included), and
# chunks kept from the start as an attention sink
CHUNK, WINDOW, SINK_CHUNKS = 3, 12, 1
SAMPLERS = {**{m: dict(num_inference_steps=4, cfg_scale=1.0) for m in STREAMING},
            "teacher": dict(num_inference_steps=50, cfg_scale=5.0)}
# Wan2.1's default negative prompt (the teacher's CFG)
NEGATIVE_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
                   "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
                   "三条腿，背景人很多，倒着走")
# the VAE's tiling, in latents
TILE_SIZE, TILE_STRIDE = (30, 52), (15, 26)


def _on_meta(cls, state_dict, **kwargs):
    """A model built without initialising its weights, then given the state dict's tensors."""
    with torch.device("meta"):
        model = cls(**kwargs)
    model.load_state_dict(state_dict, strict=True, assign=True)
    return model


def resolve_weights(model, weights=None, repo_id=DEFAULT_REPO):
    """The SyncStream checkpoint (a local file, or downloaded from the Hugging Face repo) and the Wan2.1 directory."""
    from huggingface_hub import hf_hub_download, snapshot_download
    if weights is None:
        assert not repo_id.startswith("<"), "the Hugging Face repo is not set yet: pass --weights <local .safetensors>"
        weights = hf_hub_download(repo_id, WEIGHT_FILES[model])
    wan_dir = snapshot_download(WAN_REPO, allow_patterns=["models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth",
                                                          "google/umt5-xxl/*"])
    return weights, wan_dir


class SyncStreamPipeline:

    def __init__(self, model, dit, writer, text_encoder, prompter, vae, device="cuda", offload=False):
        self.model, self.dit, self.writer = model, dit, writer
        self.text_encoder, self.prompter, self.vae = text_encoder, prompter, vae
        self.device, self.dtype, self.offload = device, torch.bfloat16, offload
        self.scheduler = FlowMatchScheduler(shift=5.0)

    @classmethod
    def from_pretrained(cls, model="student", weights=None, repo_id=DEFAULT_REPO, device="cuda", offload=False):
        """model: "student" (the final model), "teacher", or an intermediate stage, "dmd" or "grpo"; weights: a local SyncStream .safetensors instead of the Hugging Face repo;
        offload: keep the text encoder (11 GB) on the CPU except while it encodes the prompt."""
        from safetensors.torch import load_file
        assert model in WEIGHT_FILES, f"model must be one of {sorted(WEIGHT_FILES)}"
        weights, wan_dir = resolve_weights(model, weights, repo_id)
        state = load_file(weights)
        writer_state = {k[len(WRITER_PREFIX):]: v for k, v in state.items() if k.startswith(WRITER_PREFIX)}
        dit = _on_meta(WanModel, {k: v for k, v in state.items() if not k.startswith(WRITER_PREFIX)})
        writer = _on_meta(WanModel, writer_state) if writer_state else None
        assert (writer is not None) == (model in STREAMING), f"{weights} is not a SyncStream {model} checkpoint"

        text_encoder = _on_meta(WanTextEncoder, torch.load(os.path.join(wan_dir, "models_t5_umt5-xxl-enc-bf16.pth"),
                                                           map_location="cpu", weights_only=True))
        vae_state = torch.load(os.path.join(wan_dir, "Wan2.1_VAE.pth"), map_location="cpu", weights_only=True)
        vae_state = vae_state.get("model_state", vae_state)
        vae = WanVideoVAE()
        vae.model.load_state_dict(vae_state, strict=True)

        for m in (dit, writer, text_encoder, vae):
            if m is not None:
                m.eval().requires_grad_(False).to(dtype=torch.bfloat16)
        for m in (dit, writer, vae) + (() if offload else (text_encoder,)):
            if m is not None:
                m.to(device)
        prompter = Prompter(text_encoder, os.path.join(wan_dir, "google/umt5-xxl"))
        return cls(model, dit, writer, text_encoder, prompter, vae, device=device, offload=offload)

    # ---- encoders ----

    def encode_prompt(self, prompt):
        if self.offload:
            self.text_encoder.to(self.device)
        emb = self.prompter.encode(prompt, self.device)
        if self.offload:
            self.text_encoder.cpu()
            torch.cuda.empty_cache()
        return emb

    def encode_video(self, video):
        """(1, 3, T, 480, 832) in [-1, 1] -> (1, 16, latents, 60, 104)."""
        latents = self.vae.encode(video.to(dtype=self.dtype, device=self.device), device=self.device, tiled=True,
                                  tile_size=TILE_SIZE, tile_stride=TILE_STRIDE)
        return latents.to(dtype=self.dtype, device=self.device)

    def decode_video(self, latents):
        """Latents of one view -> a list of (480, 832, 3) uint8 frames."""
        frames = self.vae.decode(latents, device=self.device, tiled=True, tile_size=TILE_SIZE,
                                 tile_stride=TILE_STRIDE)[0]
        frames = ((frames.permute(1, 2, 3, 0).float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
        return list(frames)

    # ---- generation ----

    @torch.no_grad()
    def __call__(self, prompt, camera, source_video=None, num_frames=81, seed=0):
        """prompt: text; camera: (1, latents, 12), the target pose relative to the condition camera per latent frame
        (syncstream.camera.camera_embedding); source_video: None for T2MV, or (1, 3, num_frames, 480, 832) in [-1, 1]
        to re-angle it. Returns (target frames, condition frames), each a list of uint8 frames; in re-angling the
        condition frames are the source video's."""
        assert num_frames % 4 == 1, "the number of frames must be 4k + 1 (81, 161, ...)"
        assert self.model in STREAMING or num_frames <= 81, "the bidirectional teacher generates at most 81 frames"
        view_latents = (num_frames - 1) // 4 + 1
        assert camera.shape[1] == view_latents, f"{num_frames} frames need {view_latents} camera poses"
        joint = source_video is None
        sampler = SAMPLERS[self.model]
        self.scheduler.set_timesteps(sampler["num_inference_steps"])

        noise = torch.randn((1, 16, (2 if joint else 1) * view_latents, HEIGHT // 8, WIDTH // 8),
                            generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32)
        noise = noise.to(dtype=self.dtype, device=self.device)
        source = None if joint else self.encode_video(source_video)
        cam_emb = camera.to(dtype=self.dtype, device=self.device)
        context = self.encode_prompt(prompt)
        context_nega = self.encode_prompt(NEGATIVE_PROMPT) if sampler["cfg_scale"] != 1.0 else None

        if self.model in STREAMING:
            latents = self.sample_streaming(noise if joint else torch.cat([noise, source], dim=2), cam_emb, context,
                                            source, seed)
        else:
            latents = self.sample_bidirectional(noise, cam_emb, context, context_nega, sampler["cfg_scale"], source)

        target = self.decode_video(latents[:, :, :view_latents])
        if joint:
            return target, self.decode_video(latents[:, :, view_latents:])
        return target, None

    def sample_bidirectional(self, latents, cam_emb, context, context_nega, cfg_scale, source=None):
        """The teacher: every step denoises the whole clip, Euler steps with CFG. In re-angling the clean source
        latents are appended to the target's at every step."""
        view_latents = cam_emb.shape[1]
        frame_ids = None if view_latents == TRAINED_VIEW_LATENTS else torch.cat(
            [torch.arange(view_latents), TRAINED_VIEW_LATENTS + torch.arange(view_latents)])
        n = latents.shape[2]   # the generated latents: both views (T2MV) or the target (re-angling)
        for i, timestep in enumerate(tqdm(self.scheduler.timesteps)):
            t = timestep.unsqueeze(0).to(dtype=self.dtype, device=self.device)
            x = latents if source is None else torch.cat([latents, source], dim=2)
            pred = self.dit(x, t, cam_emb, context, frame_ids)
            if context_nega is not None:
                pred_nega = self.dit(x, t, cam_emb, context_nega, frame_ids)
                pred = pred_nega + cfg_scale * (pred - pred_nega)
            latents = self.scheduler.step(pred[:, :, :n], i, x[:, :, :n])
        return latents

    def sample_streaming(self, noise, cam_emb, context, source=None, seed=0):
        """The student: chunkwise causal generation of [target ; condition]. Each chunk holds CHUNK latent frames of
        BOTH views, attends to itself and to the committed chunks through per-block KV caches, and runs the few-step
        schedule: every step predicts x0 and re-noises it with fresh noise to the next level. The finished chunk is
        then committed by one more pass at timestep 0 (clean context), run by the context writer. The caches keep the
        first chunk as an attention sink and the WINDOW // CHUNK - 2 most recent ones, so the video can be of any
        length. In re-angling each chunk's condition half is the source's own chunk, clean throughout."""
        view_latents = noise.shape[2] // 2
        sizes = [min(CHUNK, view_latents - s) for s in range(0, view_latents, CHUNK)]
        starts = [sum(sizes[:i]) for i in range(len(sizes))]
        caches = [KVCache(WINDOW // CHUNK - 1, SINK_CHUNKS, CHUNK) for _ in self.dit.blocks]
        generator = torch.Generator(self.device).manual_seed(seed)
        sigmas = self.scheduler.sigmas
        latents = noise.clone()
        if source is not None:
            latents[:, :, view_latents:] = source
        for start, size in tqdm(list(zip(starts, sizes))):
            ids = torch.arange(start, start + size)
            frame_ids = torch.cat([ids, ids + TRAINED_VIEW_LATENTS])   # RoPE positions
            chunk_cam = cam_emb[:, ids.to(cam_emb.device)]
            seq = torch.cat([ids, ids + view_latents]).to(self.device)   # the chunk in the latent tensor
            x = latents[:, :, seq]
            for i, timestep in enumerate(self.scheduler.timesteps):
                t = timestep.unsqueeze(0).to(dtype=self.dtype, device=self.device)
                pred = self.dit(x, t, chunk_cam, context, frame_ids, caches)
                x = x - sigmas[i] * pred
                if i + 1 < len(sigmas):
                    noise_i = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
                    x = (1 - sigmas[i + 1]) * x + sigmas[i + 1] * noise_i
                if source is not None:
                    x = torch.cat([x[:, :, :size], latents[:, :, seq][:, :, size:]], dim=2)
            latents[:, :, seq] = x
            if start + size < view_latents:
                for cache in caches:
                    cache.commit = True
                self.writer(x, torch.zeros(1, dtype=self.dtype, device=self.device), chunk_cam, context, frame_ids,
                            caches)
                for cache in caches:
                    cache.commit = False
        return latents
