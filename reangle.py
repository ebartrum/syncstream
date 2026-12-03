"""Re-angling: re-render a video filmed by a static camera from a target camera given relative to it (fixed or
moving). The prompt describes the video's content; the result is synchronized with the source frame by frame.

    python reangle.py --video input.mp4 --prompt "A woman plays the cello in a sunlit room ..." --camera az
    python reangle.py --video input.mp4 --prompt "..." --orbit 30 -10 1.2 --num_frames 161
    python reangle.py --video input.mp4 --prompt "..." --trajectory assets/trajectories/orbit_left_60.json

The source frames are taken as they are (no frame-rate conversion), resized to cover 480x832 and centre cropped.
-> <output_dir>/<name>.mp4 (source | target), <name>_source.mp4 and <name>_target.mp4
"""
import argparse
import os

import torch

from syncstream.camera import add_camera_args, camera_embedding, poses_from_args
from syncstream.pipeline import SyncStreamPipeline
from syncstream.video_io import load_video, save_views, video_to_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=str, required=True, help="The source video, from a static camera.")
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt", type=str, help="A detailed caption of the source video.")
    prompts.add_argument("--prompt_file", type=str, help="The caption in a text file.")
    add_camera_args(parser)
    parser.add_argument("--model", choices=["student", "teacher", "dmd", "grpo"], default="student",
                        help="student: the final streaming 4-step model (default); teacher: the bidirectional 50-step "
                             "one; dmd, grpo: the student after its first two training stages.")
    parser.add_argument("--weights", type=str, default=None, help="A local checkpoint instead of the Hugging Face one.")
    parser.add_argument("--num_frames", type=int, default=81,
                        help="4k + 1 frames; the student streams videos of any length, the teacher <= 81.")
    parser.add_argument("--start_frame", type=int, default=0, help="The source frame the re-angled clip starts at.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="results/reangle")
    parser.add_argument("--name", type=str, default=None, help="Output name (default: the video's file name).")
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--offload", action="store_true",
                        help="Keep the text encoder on the CPU while denoising (for GPUs with less than ~32 GB).")
    args = parser.parse_args()

    camera = camera_embedding(poses_from_args(args, args.num_frames))
    video = load_video(args.video, args.num_frames, args.start_frame)
    pipe = SyncStreamPipeline.from_pretrained(args.model, weights=args.weights, offload=args.offload)
    prompt = args.prompt or open(args.prompt_file).read().strip()
    target, _ = pipe(prompt, camera, source_video=video, num_frames=args.num_frames, seed=args.seed)
    name = args.name or os.path.splitext(os.path.basename(args.video))[0]
    save_views(target, video_to_frames(video), args.output_dir, name, args.fps)
    print(f"{name}: {len(target)} frames -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
