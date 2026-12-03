"""Text to multi-view video: two synchronized videos of one scene, the source view from a static camera and the
target view from a camera given relative to it (fixed or moving).

    python t2mv.py --prompt "A corgi runs along a sunny beach ..." --camera az
    python t2mv.py --prompt_file prompts.txt --orbit 45 0 1 --num_frames 161
    python t2mv.py --prompt "..." --trajectory assets/trajectories/orbit_left_60.json
    python t2mv.py --model teacher --prompt "..." --camera el      # the bidirectional teacher (<= 81 frames)

-> <output_dir>/<name>.mp4 (source | target), <name>_source.mp4 and <name>_target.mp4
"""
import argparse

import torch

from syncstream.camera import add_camera_args, camera_embedding, poses_from_args
from syncstream.pipeline import SyncStreamPipeline
from syncstream.video_io import save_views


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt", type=str, help="The scene, as a detailed caption.")
    prompts.add_argument("--prompt_file", type=str, help="One prompt per line.")
    add_camera_args(parser)
    parser.add_argument("--model", choices=["student", "teacher", "dmd", "grpo"], default="student",
                        help="student: the final streaming 4-step model (default); teacher: the bidirectional 50-step "
                             "one; dmd, grpo: the student after its first two training stages.")
    parser.add_argument("--weights", type=str, default=None, help="A local checkpoint instead of the Hugging Face one.")
    parser.add_argument("--num_frames", type=int, default=81,
                        help="4k + 1 frames per view; the student streams videos of any length, the teacher <= 81.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="results/t2mv")
    parser.add_argument("--name", type=str, default=None, help="Output name (default: prompt000, prompt001, ...).")
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--offload", action="store_true",
                        help="Keep the text encoder on the CPU while denoising (for GPUs with less than ~32 GB).")
    args = parser.parse_args()

    texts = [args.prompt] if args.prompt else [l.strip() for l in open(args.prompt_file) if l.strip()]
    camera = camera_embedding(poses_from_args(args, args.num_frames))
    pipe = SyncStreamPipeline.from_pretrained(args.model, weights=args.weights, offload=args.offload)
    for i, text in enumerate(texts):
        target, source = pipe(text, camera, num_frames=args.num_frames, seed=args.seed)
        name = args.name if args.name and len(texts) == 1 else f"{args.name or 'prompt'}{i:03d}"
        save_views(target, source, args.output_dir, name, args.fps)
        print(f"{name}: {len(target)} frames -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
