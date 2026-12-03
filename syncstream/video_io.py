"""Reading a source video for re-angling and writing results."""
import os

import imageio
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from .pipeline import HEIGHT, WIDTH


def load_video(path, num_frames, start_frame=0):
    """The clip's frames start_frame .. start_frame + num_frames - 1, resized to cover 480x832 (bilinear) and centre
    cropped, as in training -> (1, 3, num_frames, 480, 832) in [-1, 1]. No frame-rate conversion is done."""
    reader = imageio.get_reader(path)
    available = reader.count_frames()
    assert available >= start_frame + num_frames, \
        f"{path} has {available} frames; {num_frames} from frame {start_frame} are needed"
    frames = []
    for i in range(start_frame, start_frame + num_frames):
        image = Image.fromarray(reader.get_data(i))
        scale = max(WIDTH / image.width, HEIGHT / image.height)
        image = TF.resize(image, (round(image.height * scale), round(image.width * scale)),
                          interpolation=TF.InterpolationMode.BILINEAR)
        image = TF.center_crop(image, (HEIGHT, WIDTH))
        frames.append(TF.normalize(TF.to_tensor(image), [0.5] * 3, [0.5] * 3))
    reader.close()
    return torch.stack(frames, dim=1)[None]


def video_to_frames(video):
    """(1, 3, T, H, W) in [-1, 1] -> a list of uint8 frames."""
    return list(((video[0].permute(1, 2, 3, 0).float().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8))


def save_video(frames, path, fps=16):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    writer = imageio.get_writer(path, fps=fps, quality=8)
    for frame in frames:
        writer.append_data(np.asarray(frame))
    writer.close()


def save_views(target, condition, output_dir, name, fps=16):
    """<name>_target.mp4, <name>_source.mp4 and <name>.mp4 (source | target side by side)."""
    save_video(target, os.path.join(output_dir, f"{name}_target.mp4"), fps)
    save_video(condition, os.path.join(output_dir, f"{name}_source.mp4"), fps)
    save_video([np.concatenate([c, t], axis=1) for c, t in zip(condition, target)],
               os.path.join(output_dir, f"{name}.mp4"), fps)
