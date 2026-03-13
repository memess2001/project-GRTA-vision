"""Vision Environment Wrapper — adds pixel rendering to gymnasium MuJoCo envs.

Design decision: PPO still acts on state observations (reuse v3 agents).
The RSSM world model observes the pixel rendering for drift detection.
This decouples control from detection → cleaner experiment.
"""
import numpy as np
import gymnasium as gym


class PixelObsWrapper(gym.Wrapper):
    """Wraps a MuJoCo env to provide both state obs AND pixel rendering.

    The step/reset API returns state obs (for PPO), but also stores
    the current pixel frame accessible via .get_pixels().

    Args:
        env: gymnasium env (must support render_mode='rgb_array')
        img_size: resize rendered frame to (H, W). Default (64, 64).
    """

    def __init__(self, env: gym.Env, img_size: tuple = (64, 64)):
        super().__init__(env)
        self.img_size = img_size
        self._current_pixels = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._render_and_store()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._render_and_store()
        return obs, reward, terminated, truncated, info

    def _render_and_store(self):
        """Render current frame and resize."""
        frame = self.env.render()  # (H, W, 3) uint8
        if frame is not None and (frame.shape[0] != self.img_size[0]
                                   or frame.shape[1] != self.img_size[1]):
            # Simple bilinear resize without cv2 dependency
            frame = _resize_frame(frame, self.img_size)
        self._current_pixels = frame

    def get_pixels(self) -> np.ndarray:
        """Get current pixel observation as float32 in [0, 1].
        Shape: (3, H, W) — channel-first for PyTorch conv layers."""
        if self._current_pixels is None:
            return np.zeros((3,) + self.img_size, dtype=np.float32)
        # uint8 [0,255] → float32 [0,1], HWC → CHW
        frame = self._current_pixels.astype(np.float32) / 255.0
        return np.transpose(frame, (2, 0, 1))  # (3, H, W)

    def get_pixels_uint8(self) -> np.ndarray:
        """Get raw uint8 pixels (H, W, 3)."""
        if self._current_pixels is None:
            return np.zeros(self.img_size + (3,), dtype=np.uint8)
        return self._current_pixels.copy()


def _resize_frame(frame: np.ndarray, target_size: tuple) -> np.ndarray:
    """Bilinear resize without external dependencies.
    frame: (H, W, 3) uint8, target_size: (H_new, W_new)."""
    h_new, w_new = target_size
    h_old, w_old = frame.shape[:2]

    # Create coordinate grids
    y_ratio = h_old / h_new
    x_ratio = w_old / w_new
    y_coords = (np.arange(h_new) + 0.5) * y_ratio - 0.5
    x_coords = (np.arange(w_new) + 0.5) * x_ratio - 0.5

    y_coords = np.clip(y_coords, 0, h_old - 1)
    x_coords = np.clip(x_coords, 0, w_old - 1)

    y0 = np.floor(y_coords).astype(int)
    y1 = np.minimum(y0 + 1, h_old - 1)
    x0 = np.floor(x_coords).astype(int)
    x1 = np.minimum(x0 + 1, w_old - 1)

    wy = (y_coords - y0).reshape(-1, 1, 1)
    wx = (x_coords - x0).reshape(1, -1, 1)

    out = (frame[y0][:, x0] * (1 - wy) * (1 - wx) +
           frame[y1][:, x0] * wy * (1 - wx) +
           frame[y0][:, x1] * (1 - wy) * wx +
           frame[y1][:, x1] * wy * wx)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_vision_env(env_name: str, img_size: tuple = (64, 64)) -> PixelObsWrapper:
    """Create a MuJoCo env with pixel observation capability.

    Args:
        env_name: one of 'HalfCheetah', 'Walker2d', 'Hopper', 'Ant'
        img_size: pixel observation size (H, W)

    Returns:
        PixelObsWrapper around the base env
    """
    # Environment ID mapping (consistent with v3)
    ENV_IDS = {
        "HalfCheetah": "HalfCheetah-v5",
        "Walker2d": "Walker2d-v5",
        "Hopper": "Hopper-v5",
        "Ant": "Ant-v5",
    }
    env_id = ENV_IDS[env_name]
    base_env = gym.make(env_id, render_mode="rgb_array")
    return PixelObsWrapper(base_env, img_size=img_size)
