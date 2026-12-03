"""The flow-matching schedule of Wan2.1 (shift 5), from DiffSynth-Studio (Apache-2.0)."""
import torch


class FlowMatchScheduler:

    def __init__(self, shift=5.0, num_train_timesteps=1000):
        self.shift, self.num_train_timesteps = shift, num_train_timesteps

    def set_timesteps(self, num_inference_steps):
        sigmas = torch.linspace(1.0, 0.0, num_inference_steps + 1)[:-1]
        self.sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)
        self.timesteps = self.sigmas * self.num_train_timesteps

    def step(self, model_output, i, sample):
        """One Euler step from sigmas[i] to sigmas[i + 1] (to 0 after the last)."""
        sigma_next = self.sigmas[i + 1] if i + 1 < len(self.sigmas) else 0
        return sample + model_output * (sigma_next - self.sigmas[i])
