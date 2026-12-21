<div align="center">

# SyncStream: Implicit Two-View Video Streaming

**Edward Bartrum** · **Wonbong Jang** · **Iasonas Kokkinos** · **Jong Chul Ye**

UCL · Independent Researcher · Imperial College London · KAIST

[![arXiv](https://img.shields.io/badge/arXiv-TODO-b31b1b.svg)](TODO)
[![Project page](https://img.shields.io/badge/Project-Page-blue.svg)](https://ebartrum.github.io/syncstream)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-yellow.svg)](https://huggingface.co/ebartrum/SyncStream)
[![License](https://img.shields.io/badge/Code-Apache%202.0-green.svg)](LICENSE)

</div>

<p align="center"><img src="assets/teaser.png" width="100%" alt="SyncStream: one causal 4-step model for text-to-two-view generation and re-angling"></p>

We introduce SyncStream, a few-step model that streams synchronised two-view video: two views of one dynamic scene,
generated jointly, with the first frames ready in under a second. One autoregressive network performs two tasks:
generating both views from a text prompt, and re-angling a live video feed to a new camera. The method is implicit: it
reconstructs no 3D geometry at inference, and a 3D network is used only during training, to reward the relative pose of
the generated views. With fixed cameras, the few-step student, distilled from a bidirectional teacher, has lower pose
error than that teacher and produces an 81-frame two-view video 24× faster.

Highlights:

- ⚡ **Fast**: first frames of both views in **0.9 s**, then **7.6 two-view frame pairs per second** (re-angling:
  0.8 s and 8.1 FPS), on one B200.
- 🎥 **Fixed or moving cameras**: the target camera can move relative to the source over time.
- ♾️ **Any length**: a KV cache of an attention sink plus the two most recent chunks streams videos far longer than
  the 81 training frames, at constant memory.
- 🧩 **Implicit geometry**: no depth, point clouds or 3D reconstruction at inference. The two views are denoised
  together by one video model.

This repository is the inference code. It provides two models:

| model | what it is | sampler | length |
|---|---|---|---|
| `student` (default) | the final SyncStream model: the causal few-step student after DMD, pose-reward post-training and a final frame-quality DMD stage | streaming, chunks of 12 frames, 4 steps, no CFG | any |
| `teacher` | the bidirectional two-view model the student is distilled from | 50 steps, CFG 5 | up to 81 frames |

The intermediate stages of the student are also available, for comparison with the paper's ablations: `dmd` (after
DMD distillation from the teacher) and `grpo` (after GRPO post-training on a pose reward, before the final
frame-quality DMD stage). They sample like `student`; pick one with `--model`.

## Setup

```bash
git clone https://github.com/ebartrum/syncstream.git && cd syncstream
conda create -n syncstream python=3.11 && conda activate syncstream
# PyTorch built for your CUDA driver (see pytorch.org), e.g. for CUDA 12.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt          # optionally also flash-attn
```

The weights download from Hugging Face on first use: the SyncStream checkpoint, and the text encoder, tokenizer and
VAE of [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The umT5 text encoder alone takes 11 GB of
GPU memory; `--offload` keeps it on the CPU except while it encodes the prompt.

## Text to two-view video

<p align="center"><img src="assets/t2mv_gallery.jpg" width="100%" alt="Two-view videos generated from text, with a fixed and a moving target camera"></p>
<p align="center"><em>Both views generated from a prompt: a fixed 45° azimuth offset (top) and a target camera that
moves relative to the static source camera (bottom).</em></p>

```bash
python t2mv.py --camera az --prompt_file examples/prompts/couple.txt
```

writes `results/t2mv/prompt000.mp4` (source view | target view) and each view on its own. `--prompt "..."` takes a
prompt directly, and `--prompt_file` one prompt per line. The model was trained on detailed captions of about 100 words describing the scene and its motion,
ending in "Static camera, fixed viewpoint." (the source camera is always static); prompts in that style work best.
`bash examples/t2mv_examples.sh` generates the text-to-two-view results of our project page (fixed and moving cameras,
and 30 s videos) from their prompts in [`examples/prompts/`](examples/prompts).

## Re-angling

```bash
python reangle.py --video examples/videos/podcaster.mp4 --prompt_file examples/captions/podcaster.txt --camera az
```

re-renders a video filmed by a **static** camera from the target camera. The prompt should describe the video
(`--prompt "..."` gives it directly). The first `--num_frames` frames (from `--start_frame`) are used as they
are, resized to cover 480x832 and centre cropped.

<p align="center"><img src="assets/reangle_multiview.jpg" width="90%" alt="One input video re-angled from eight cameras"></p>
<p align="center"><em>One input video (centre) re-angled from eight fixed cameras on a 30° cone around the source
camera, 129 frames each. Reproduce it with <code>examples/</code>.</em></p>

[`examples/`](examples) holds the source videos, captions and cameras of the re-angling results on our project page,
and `bash examples/reangle_examples.sh` re-angles them all (fixed cameras on long videos, and moving cameras). The
videos are UltraVideo clips for non-commercial research use only; see [examples/README.md](examples/README.md).

## Cameras

The target camera is given relative to the static source camera (`--camera`, `--orbit` or `--trajectory`):

- `--camera az | el | dis` are the three fixed relative poses of the MV-Forcing benchmark used in the paper: a 30°
  azimuth offset, a 20° elevation offset, and a 1 m dolly towards the scene.
- `--orbit YAW PITCH DIST` is a fixed pose on an orbit around the point 3 m in front of the source camera, with the
  target looking at it: `YAW` in degrees (+ turns the target to its right, moving it to the left), `PITCH` in degrees
  (+ looks up, moving it down), and `DIST`, the distance to that point relative to the source's (1 = on the orbit,
  > 1 further back). Training covered |yaw| <= 60, |pitch| <= 30 and 0.5 <= dist <= 1.7.
- `--trajectory file.json` is a **moving** target camera, given as keyframes of the same orbit parameters and
  interpolated linearly between them:

  ```json
  {"keyframes": [{"frame": 0, "yaw": 0, "pitch": 0, "dist": 1},
                 {"frame": 80, "yaw": 60, "pitch": 0, "dist": 1}]}
  ```

  Examples are in [`assets/trajectories/`](assets/trajectories); the first above is the paper's linear moving camera
  (0.75° per frame). A file can instead give arbitrary poses, `{"c2w": [...]}`: one 3x4 camera-to-world matrix per
  latent frame (frames 0, 4, 8, ...), relative to the source camera, with x right, y down, z forward and
  translations in metres; or one fixed pose for the whole video, `{"pose": [...]}` (e.g.
  [`examples/cameras/`](examples/cameras)).

The model reads one pose per latent frame (every 4th frame), so a trajectory can change direction at any 4-frame step.

## Long videos

The student keeps the first chunk as an attention sink plus the two most recent chunks in its KV cache, so it
streams videos of any length (`--num_frames` = 4k + 1) at constant memory and time per chunk:

```bash
python t2mv.py --num_frames 481 --camera az --prompt_file examples/prompts/workbench.txt          # 30 s at 16 fps
python t2mv.py --num_frames 161 --trajectory "assets/trajectories/orbit_yaw_-60_to_60_161f.json" \
    --prompt_file examples/prompts/clownfish.txt                                                  # a 120° orbit
```

## General usage

The scripts above are thin wrappers around `SyncStreamPipeline`, which can be called directly:

```python
from syncstream import SyncStreamPipeline, PRESETS, camera_embedding, static_poses
from syncstream.video_io import load_video

pipe = SyncStreamPipeline.from_pretrained("student")
camera = camera_embedding(static_poses(PRESETS["az"], 81))

# text to two-view video: lists of (480, 832, 3) uint8 frames
target, source = pipe(open("examples/prompts/couple.txt").read(), camera, num_frames=81)
# re-angling
video = load_video("examples/videos/podcaster.mp4", 81)
target, _ = pipe(open("examples/captions/podcaster.txt").read(), camera, source_video=video, num_frames=81)
```

## Citation

```bibtex
@article{bartrum2026syncstream,
  title   = {SyncStream: Implicit Two-View Video Streaming},
  author  = {Bartrum, Edward and Jang, Wonbong and Kokkinos, Iasonas and Ye, Jong Chul},
  journal = {arXiv preprint arXiv:TODO},
  year    = {2026}
}
```

## Acknowledgements

SyncStream builds on [Wan2.1](https://github.com/Wan-Video/Wan2.1), [ReCamMaster](https://github.com/KwaiVGI/ReCamMaster),
[Self Gradient Forcing Plus](https://github.com/Zihan-Su/Self_Gradient_Forcing_Plus) and
[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio); see [NOTICE](NOTICE).
