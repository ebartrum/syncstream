"""Camera requests: the TARGET camera's pose relative to the static SOURCE (condition) camera.

Convention (the training data's): camera-to-world matrices with the source camera at the identity, x right, y down,
z forward, translations in metres. The model reads one 3x4 pose per latent frame, i.e. at pixel frames 0, 4, 8, ...,
so a pose that changes over those frames is a moving target camera.

The friendly parameterisation is an ORBIT around a point LOOK_AT, 3 m in front of the source camera, with the target
always looking at it (the geometry of the SynCamMaster / MV-Forcing test rig and of our designed training
trajectories):

    yaw     degrees, + turns the target to its right, i.e. moves it to the LEFT along the orbit
    pitch   degrees, + makes the target look up, i.e. moves it DOWN
    dist    distance to LOOK_AT in units of the source's (3 m): 1 is on the orbit, > 1 further back (a dolly out),
            < 1 closer

PRESETS hold the three relative poses of the MV-Forcing benchmark exactly, as the paper's T2MV tables use them:
`az` (30 deg azimuth, the target to the source's right, yaw -30), `el` (20 deg elevation, the source raised and
looking down, the target level) and `dis` (a pure dolly, the target 1 m in front of the source).
"""
import json
import math

import numpy as np
import torch

LOOK_AT = np.array([0.0, 0.0, 3.0])
RADIUS = 3.0
LATENT_STRIDE = 4   # pixel frames per latent frame (the first latent holds frame 0 alone)

PRESETS = {
    "az": [[0.866025, 0.0, -0.5, 1.5],
           [0.0, 1.0, 0.0, 0.0],
           [0.5, 0.0, 0.866025, 0.402]],
    "el": [[1.0, 0.0, 0.0, 0.0],
           [0.0, 0.9396924224189922, -0.3420197897778783, 1.0260595529635168],
           [0.0, 0.3420197897778782, 0.9396924224189923, 0.3734548286563637]],
    "dis": [[1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0]],
    "identity": [[1.0, 0.0, 0.0, 0.0],
                 [0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0, 0.0]],
}


def num_latents(num_frames):
    assert num_frames % LATENT_STRIDE == 1, "the number of frames must be 4k + 1 (81, 161, ...)"
    return (num_frames - 1) // LATENT_STRIDE + 1


def orbit_pose(yaw, pitch, dist):
    """The 4x4 c2w (relative to the source camera) on the orbit, looking at LOOK_AT."""
    y, p = math.radians(yaw), math.radians(pitch)
    z = np.array([math.cos(p) * math.sin(y), -math.sin(p), math.cos(p) * math.cos(y)])   # forward
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    m[:3, 3] = LOOK_AT - dist * RADIUS * z
    return m


def orbit_at(keyframes, frame):
    """(yaw, pitch, dist) at a pixel frame, linear between keyframes and held before the first / after the last.
    keyframes: [{"frame": int, "yaw": float, "pitch": float, "dist": float}, ...] sorted by frame."""
    params = lambda k: (k.get("yaw", 0.0), k.get("pitch", 0.0), k.get("dist", 1.0))
    if frame <= keyframes[0]["frame"]:
        return params(keyframes[0])
    for a, b in zip(keyframes, keyframes[1:]):
        if frame <= b["frame"]:
            s = (frame - a["frame"]) / (b["frame"] - a["frame"])
            return tuple(u + s * (v - u) for u, v in zip(params(a), params(b)))
    return params(keyframes[-1])


def keyframe_poses(keyframes, num_frames):
    """(latents, 3, 4) poses of a keyframed orbit trajectory, at pixel frames 0, 4, ..., num_frames - 1."""
    keyframes = sorted(keyframes, key=lambda k: k["frame"])
    return np.stack([orbit_pose(*orbit_at(keyframes, f))[:3] for f in range(0, num_frames, LATENT_STRIDE)])


def static_poses(pose, num_frames):
    """(latents, 3, 4): one fixed relative pose for the whole video."""
    return np.repeat(np.asarray(pose, dtype=np.float64)[None, :3], num_latents(num_frames), axis=0)


def load_trajectory(path, num_frames):
    """A camera file: {"keyframes": [{"frame", "yaw", "pitch", "dist"}, ...]} (an orbit trajectory, see
    keyframe_poses), {"pose": 3x4} (one fixed pose) or {"c2w": [3x4 pose per latent frame]} (any poses), the poses in
    this module's convention."""
    with open(path) as f:
        spec = json.load(f)
    if "keyframes" in spec:
        return keyframe_poses(spec["keyframes"], num_frames)
    if "pose" in spec:
        return static_poses(spec["pose"], num_frames)
    poses = np.asarray(spec["c2w"], dtype=np.float64)[:, :3]
    assert len(poses) == num_latents(num_frames), \
        f"{path}: {len(poses)} poses, but {num_frames} frames need one per latent frame ({num_latents(num_frames)})"
    return poses


def camera_embedding(poses):
    """(latents, 3, 4) relative poses -> the model's camera input, (1, latents, 12) in bfloat16."""
    return torch.as_tensor(np.asarray(poses)[:, :3], dtype=torch.float32).reshape(1, -1, 12).to(torch.bfloat16)


def add_camera_args(parser):
    group = parser.add_argument_group("target camera (relative to the static source camera; give one)")
    group.add_argument("--camera", choices=sorted(PRESETS), default=None,
                       help="A fixed relative pose of the MV-Forcing benchmark: az (30 deg azimuth), el (20 deg "
                            "elevation), dis (1 m dolly forward), or identity.")
    group.add_argument("--orbit", type=float, nargs=3, metavar=("YAW", "PITCH", "DIST"), default=None,
                       help="A fixed pose on the orbit around the point 3 m ahead (see syncstream/camera.py), "
                            "e.g. --orbit -30 0 1 is (to 1e-4) the az preset.")
    group.add_argument("--trajectory", type=str, default=None,
                       help="A JSON camera file: a moving target camera (assets/trajectories/) or a fixed pose.")


def poses_from_args(args, num_frames):
    given = [x is not None for x in (args.camera, args.orbit, args.trajectory)]
    assert sum(given) == 1, "give exactly one of --camera, --orbit and --trajectory"
    if args.camera is not None:
        return static_poses(PRESETS[args.camera], num_frames)
    if args.orbit is not None:
        return static_poses(orbit_pose(*args.orbit), num_frames)
    return load_trajectory(args.trajectory, num_frames)
