"""Pixel-Level Drift Injection — analogous to v3's LatentDriftWrapper but at pixel level.

v3 corrupts observation dimensions directly: obs[d] += drift
Project D corrupts pixel frames: pixels[region] += brightness_shift

Design: wraps PixelObsWrapper, intercepts get_pixels() to apply corruption.
The state-based obs (for PPO) remains uncorrupted — only the visual stream drifts.
This cleanly separates: PPO behavior is invariant, RSSM PE change = purely visual drift.
"""
import numpy as np
import math
from vision_env import PixelObsWrapper


class PixelDriftWrapper:
    """Wraps a PixelObsWrapper to inject pixel-level drift.

    The underlying env step/reset API is delegated unchanged.
    Only get_pixels() and get_pixels_uint8() apply drift.

    Drift types:
        brightness: additive offset to pixel values (primary — analogous to v3 obs shift)
        noise: Gaussian noise with σ proportional to ε
        tint: shift a single color channel

    Args:
        env: PixelObsWrapper instance
        drift_start_step: step at which drift begins (default 300, same as v3)
        drift_intensity: ε parameter controlling drift magnitude
        profile: "linear" or "sinusoidal" (same as v3)
        drift_type: "brightness", "noise", or "tint"
        drift_region: "full" (all pixels) or "upper_half" (spatial selectivity)
    """

    def __init__(self, env: PixelObsWrapper,
                 drift_start_step: int = 300,
                 drift_intensity: float = 0.001,
                 profile: str = "linear",
                 drift_type: str = "brightness",
                 drift_region: str = "full"):
        self.env = env
        self.drift_start_step = drift_start_step
        self.drift_intensity = drift_intensity
        self.profile = profile
        self.drift_type = drift_type
        self.drift_region = drift_region
        self.current_step = 0
        self._rng = np.random.RandomState(42)

    def reset(self, **kwargs):
        self.current_step = 0
        self._rng = np.random.RandomState(kwargs.get("seed", 42))
        return self.env.reset(**kwargs)

    def step(self, action):
        result = self.env.step(action)
        self.current_step += 1
        return result

    def get_pixels(self) -> np.ndarray:
        """Get pixel observation with drift applied. Float32 [0,1], shape (3,H,W)."""
        pixels = self.env.get_pixels()  # (3, H, W) float32 [0,1]
        if self.current_step < self.drift_start_step:
            return pixels
        return self._apply_drift(pixels)

    def get_pixels_uint8(self) -> np.ndarray:
        """Get pixel observation with drift applied. Uint8 [0,255], shape (H,W,3)."""
        pixels = self.env.get_pixels_uint8()  # (H, W, 3) uint8
        if self.current_step < self.drift_start_step:
            return pixels
        # Convert to float, apply drift, convert back
        pixels_f = pixels.astype(np.float32) / 255.0
        pixels_chw = np.transpose(pixels_f, (2, 0, 1))
        drifted = self._apply_drift(pixels_chw)
        drifted_hwc = np.transpose(drifted, (1, 2, 0))
        return np.clip(drifted_hwc * 255, 0, 255).astype(np.uint8)

    def _compute_drift_magnitude(self) -> float:
        """Compute drift value at current step (same formulas as v3)."""
        t = self.current_step - self.drift_start_step
        e = self.drift_intensity

        if self.profile == "linear":
            return e * t
        elif self.profile == "sinusoidal":
            return e * math.sin(2 * math.pi * 0.01 * t)
        else:
            return e * t

    def _apply_drift(self, pixels: np.ndarray) -> np.ndarray:
        """Apply drift to (3, H, W) float32 [0,1] pixels."""
        magnitude = self._compute_drift_magnitude()
        out = pixels.copy()
        _, H, W = out.shape

        # Determine spatial region
        if self.drift_region == "upper_half":
            h_start, h_end = 0, H // 2
        else:  # "full"
            h_start, h_end = 0, H

        if self.drift_type == "brightness":
            # Additive brightness shift — most analogous to v3's obs += drift
            out[:, h_start:h_end, :] += magnitude

        elif self.drift_type == "noise":
            # Gaussian noise with σ = |magnitude|
            sigma = abs(magnitude)
            noise = self._rng.randn(3, h_end - h_start, W).astype(np.float32) * sigma
            out[:, h_start:h_end, :] += noise

        elif self.drift_type == "tint":
            # Color tint: shift red channel only
            out[0, h_start:h_end, :] += magnitude

        return np.clip(out, 0.0, 1.0)

    # --- Delegate env API ---
    def close(self):
        self.env.close()

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space

    def __getattr__(self, name):
        """Delegate attribute access to wrapped env."""
        return getattr(self.env, name)


def make_drifted_vision_env(env_name: str, intensity: float, profile: str,
                             drift_type: str = "brightness",
                             drift_region: str = "full",
                             img_size: tuple = (64, 64)) -> PixelDriftWrapper:
    """Convenience: create vision env with pixel drift.

    Args:
        env_name: 'HalfCheetah', 'Walker2d', etc.
        intensity: ε for drift magnitude
        profile: 'linear' or 'sinusoidal'
        drift_type: 'brightness', 'noise', or 'tint'
        drift_region: 'full' or 'upper_half'
        img_size: pixel frame size

    Returns:
        PixelDriftWrapper ready for use
    """
    from vision_env import make_vision_env
    base_env = make_vision_env(env_name, img_size=img_size)
    return PixelDriftWrapper(base_env,
                              drift_intensity=intensity,
                              profile=profile,
                              drift_type=drift_type,
                              drift_region=drift_region)
