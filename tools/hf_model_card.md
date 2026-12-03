---
license: apache-2.0
base_model:
  - Wan-AI/Wan2.1-T2V-1.3B
  - KwaiVGI/ReCamMaster-Wan2.1
  - ZihanSu/Self_Gradient_Forcing_Plus
pipeline_tag: text-to-video
tags:
  - video-generation
  - multi-view
  - camera-control
  - autoregressive
  - streaming
---

# SyncStream: Implicit Two-View Video Streaming

**Edward Bartrum · Wonbong Jang · Iasonas Kokkinos · Jong Chul Ye**

[Paper](TODO) · [Code](https://github.com/ebartrum/syncstream) · [Project page](TODO)

SyncStream streams synchronised two-view video: two views of one dynamic scene, generated jointly, chunk by chunk,
in four denoising steps. One autoregressive model does both **text-to-two-view generation** and **re-angling** of a
streaming input video, with the second camera fixed or moving relative to the first. Its first frames are ready in
under a second, and it streams videos of any length.

## Files

| file | model | sampler |
|---|---|---|
| `syncstream_student.safetensors` | **SyncStream**, the final model of the paper: the causal few-step student (DMD, pose-reward post-training, then a frame-quality DMD stage). Holds two Wan2.1-1.3B-sized networks: the denoiser and the context writer that commits finished chunks to the KV cache. | streaming, 4 steps, no CFG, any length |
| `syncstream_teacher.safetensors` | the bidirectional two-view teacher the student is distilled from | 50 steps, CFG 5, up to 81 frames |
| `syncstream_dmd.safetensors` | intermediate stage: the student after DMD distillation from the teacher | as the student |
| `syncstream_grpo.safetensors` | intermediate stage: the student after GRPO on a pose reward, before the frame-quality DMD stage | as the student |

All are bfloat16. The stages run teacher → `dmd` → `grpo` → `student`; select one with `--model`. The text
encoder, tokenizer and VAE are Wan2.1's and are downloaded from
[Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) by the code.

## Usage

```bash
git clone https://github.com/ebartrum/syncstream.git && cd syncstream
pip install -r requirements.txt
python t2mv.py --camera az --prompt "The video captures ..."                    # text to two-view video
python reangle.py --video input.mp4 --camera az --prompt "The video captures ..."   # re-angling
```

The weights download automatically. See the [code repository](https://github.com/ebartrum/syncstream) for cameras,
moving trajectories, long videos and the Python API.

## Licence and acknowledgements

Released under the Apache License 2.0. SyncStream is fine-tuned from
[Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) and
[ReCamMaster](https://huggingface.co/KwaiVGI/ReCamMaster-Wan2.1), and the student's two networks (denoiser and context
writer) start from [Self Gradient Forcing Plus](https://huggingface.co/ZihanSu/Self_Gradient_Forcing_Plus), all
Apache-2.0.

## Citation

```bibtex
@article{bartrum2026syncstream,
  title   = {SyncStream: Implicit Two-View Video Streaming},
  author  = {Bartrum, Edward and Jang, Wonbong and Kokkinos, Iasonas and Ye, Jong Chul},
  journal = {arXiv preprint arXiv:TODO},
  year    = {2026}
}
```
