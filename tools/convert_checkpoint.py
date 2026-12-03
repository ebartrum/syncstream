"""Convert a training checkpoint (recammaster-style .ckpt: the full DiT state dict, plus the SGF+ context writer
under `writer.` for the student) into the release's bfloat16 .safetensors.

    python tools/convert_checkpoint.py --model student --ckpt gloss_dmd_o2000_ema.ckpt --out syncstream_student.safetensors
    python tools/convert_checkpoint.py --model teacher --ckpt shortft_step2500_ema.ckpt --out syncstream_teacher.safetensors
"""
import argparse
import hashlib
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from syncstream.dit import WanModel
from syncstream.pipeline import WRITER_PREFIX


def md5(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["student", "teacher", "dmd", "grpo"], required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    print(f"{args.ckpt}: md5 {md5(args.ckpt)}", flush=True)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        expected = set(WanModel().state_dict())
    denoiser = {k for k in state if not k.startswith(WRITER_PREFIX)}
    writer = {k[len(WRITER_PREFIX):] for k in state if k.startswith(WRITER_PREFIX)}
    assert denoiser == expected, f"denoiser keys: missing {sorted(expected - denoiser)[:5]}, unexpected {sorted(denoiser - expected)[:5]}"
    streaming = args.model != "teacher"
    assert (writer == expected) if streaming else not writer, \
        f"a {args.model} checkpoint must {'carry' if streaming else 'not carry'} an SGF+ context writer"
    out = {k: v.to(torch.bfloat16).contiguous() for k, v in state.items()}
    save_file(out, args.out, metadata={"model": f"syncstream_{args.model}", "source_md5": md5(args.ckpt)})
    print(f"{args.out}: {len(out)} tensors, {os.path.getsize(args.out) / 1e9:.2f} GB, md5 {md5(args.out)}")


if __name__ == "__main__":
    main()
