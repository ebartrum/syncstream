"""Development check: the release sampler against the research code it was extracted from (the recammaster repo's
inference_recammaster.py), same weights, same seed, same inputs. Every case must give identical frames.

    python tools/check_equivalence.py --recammaster_dir ~/repos/recammaster \
        --student_ckpt gloss_dmd_o2000_ema.ckpt --student_weights syncstream_student.safetensors \
        --teacher_ckpt shortft_step2500_ema.ckpt --teacher_weights syncstream_teacher.safetensors \
        --source_video some_static_clip.mp4

Needs a GPU with ~40 GB free (both pipelines are loaded at once) and the same attention backend for both (flash-attn
if installed, else PyTorch SDPA; the research code also falls back to sageattention, which the release does not use).
"""
import argparse
import gc
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from syncstream.camera import PRESETS, camera_embedding, keyframe_poses, static_poses
from syncstream.pipeline import NEGATIVE_PROMPT, SyncStreamPipeline
from syncstream.video_io import load_video

PROMPT = ("A golden retriever runs across a grassy park on a sunny afternoon, its ears flapping, trees and a wooden "
          "bench in the background. Static camera, fixed viewpoint.")


def research_pipeline(recammaster_dir, ckpt):
    sys.path.insert(0, recammaster_dir)
    cwd = os.getcwd()
    os.chdir(recammaster_dir)   # its loader reads models/Wan-AI/... relative to the repo
    try:
        from inference_recammaster import load_pipeline, generate
        return load_pipeline(ckpt), generate
    finally:
        os.chdir(cwd)


def compare(name, old, new):
    old, new = np.stack([np.asarray(f) for f in old]), np.stack([np.asarray(f) for f in new])
    diff = np.abs(old.astype(np.int16) - new.astype(np.int16))
    status = "IDENTICAL" if diff.max() == 0 else f"DIFFERENT (max {diff.max()}, mean {diff.mean():.4f})"
    print(f"[{name}] {old.shape} {status}", flush=True)
    return diff.max() == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recammaster_dir", required=True)
    parser.add_argument("--student_ckpt", required=True)
    parser.add_argument("--student_weights", required=True)
    parser.add_argument("--teacher_ckpt", default=None)
    parser.add_argument("--teacher_weights", default=None)
    parser.add_argument("--source_video", default=None, help="A static-camera clip of >= 161 frames, for re-angling.")
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    ok = []

    def run(model, ckpt, weights, cases):
        old_pipe, generate = research_pipeline(args.recammaster_dir, ckpt)
        new_pipe = SyncStreamPipeline.from_pretrained(model, weights=weights)
        for name, poses, num_frames, source in cases:
            camera = camera_embedding(poses)
            video = None if source is None else load_video(source, num_frames)
            kw = (dict(cfg_scale=1.0, num_inference_steps=4, causal_chunk=3, few_step=True, causal_window=12,
                       causal_sink=1) if model == "student" else dict(cfg_scale=5.0, num_inference_steps=50))
            torch.manual_seed(args.seed)   # the research sampler re-noises from the global CUDA generator
            old = generate(old_pipe, [PROMPT], video, camera, num_frames=num_frames, seed=args.seed,
                           negative_prompt=NEGATIVE_PROMPT, **kw)
            new = new_pipe(PROMPT, camera, source_video=video, num_frames=num_frames, seed=args.seed)
            if source is None:
                ok.append(compare(f"{model} {name} target", old[0], new[0]))
                ok.append(compare(f"{model} {name} condition", old[1], new[1]))
            else:
                ok.append(compare(f"{model} {name}", old, new[0]))
        del old_pipe, new_pipe
        gc.collect()
        torch.cuda.empty_cache()

    moving = lambda n: keyframe_poses([{"frame": 0, "yaw": 0}, {"frame": n - 1, "yaw": 0.75 * (n - 1)}], n)
    cases = [("t2mv az 81", static_poses(PRESETS["az"], 81), 81, None),
             ("t2mv moving 81", moving(81), 81, None),
             ("t2mv el 161", static_poses(PRESETS["el"], 161), 161, None)]
    if args.source_video:
        cases.append(("reangle dis 161", static_poses(PRESETS["dis"], 161), 161, args.source_video))
    run("student", args.student_ckpt, args.student_weights, cases)
    if args.teacher_ckpt:
        cases = [("t2mv az 81", static_poses(PRESETS["az"], 81), 81, None),
                 ("t2mv moving 33", moving(33), 33, None)]
        if args.source_video:
            cases.append(("reangle el 81", static_poses(PRESETS["el"], 81), 81, args.source_video))
        run("teacher", args.teacher_ckpt, args.teacher_weights, cases)
    print("ALL IDENTICAL" if all(ok) else f"{ok.count(False)} of {len(ok)} cases differ")


if __name__ == "__main__":
    with torch.no_grad():
        main()
