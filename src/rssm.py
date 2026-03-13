"""Minimal RSSM — lightweight vision-based world model for drift detection.

Architecture:
    CNN Encoder:  (3, 64, 64) pixel obs  →  z (latent_dim)
    GRU Trans:    (z_t, a_t)             →  z_{t+1} predicted
    CNN Decoder:  z                       →  (3, 64, 64) reconstructed obs

PE signal: ||z_pred - z_actual||²  (MSE in latent space)
This is directly analogous to v3's ||obs_pred - obs_actual||² but in learned latent space.

NOT full DreamerV3: no stochastic latent, no reward head, no actor-critic.
Minimal design for one purpose: produce PE signal for drift detection.
"""
import torch
import torch.nn as nn
import numpy as np


class CNNEncoder(nn.Module):
    """Image (3, 64, 64) → latent vector (latent_dim)."""

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        # 4 conv layers: 64→32→16→8→4
        self.convs = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),   # (32, 32, 32)
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # (64, 16, 16)
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), # (128, 8, 8)
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),# (256, 4, 4)
            nn.ReLU(),
        )
        # 256 * 4 * 4 = 4096
        self.fc = nn.Linear(256 * 4 * 4, latent_dim)
        self.ln = nn.LayerNorm(latent_dim)  # bound latent space

    def forward(self, x):
        """x: (batch, 3, 64, 64) → (batch, latent_dim), LayerNorm bounded"""
        h = self.convs(x)
        h = h.reshape(h.size(0), -1)
        return self.ln(self.fc(h))


class CNNDecoder(nn.Module):
    """Latent vector (latent_dim) → reconstructed image (3, 64, 64)."""

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)
        self.deconvs = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # (128, 8, 8)
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # (64, 16, 16)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # (32, 32, 32)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),     # (3, 64, 64)
            nn.Sigmoid(),  # output in [0, 1] to match input range
        )

    def forward(self, z):
        """z: (batch, latent_dim) → (batch, 3, 64, 64)"""
        h = self.fc(z)
        h = h.reshape(h.size(0), 256, 4, 4)
        return self.deconvs(h)


class TransitionModel(nn.Module):
    """GRU-based transition: (z_t, a_t) → z_{t+1}.

    Uses a GRU with the action as input conditioning.
    Hidden state = current latent z.
    """

    def __init__(self, latent_dim: int = 128, act_dim: int = 6,
                 hidden_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        # Project (z, a) → GRU input
        self.input_fc = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.output_fc = nn.Linear(hidden_dim, latent_dim)

        # Hidden state for sequential prediction
        self._h = None

    def reset_hidden(self, batch_size: int = 1, device=None):
        """Reset GRU hidden state."""
        self._h = torch.zeros(batch_size, self.hidden_dim, device=device)

    def forward(self, z, a):
        """Predict next latent given current latent and action.
        z: (batch, latent_dim), a: (batch, act_dim)
        Returns: z_next_pred (batch, latent_dim)
        """
        x = self.input_fc(torch.cat([z, a], dim=-1))
        if self._h is None or self._h.size(0) != z.size(0):
            self.reset_hidden(z.size(0), z.device)
        self._h = self.gru(x, self._h)
        return self.output_fc(self._h)


class MiniRSSM(nn.Module):
    """Minimal RSSM combining encoder, transition, and decoder.

    Training losses:
        L_recon  = ||decode(z_t) - obs_t||²     (reconstruction)
        L_trans  = ||z_pred_{t+1} - z_{t+1}||²  (transition, stop-grad on target)

    PE signal for drift detection:
        pe_t = ||z_pred_{t+1} - encode(obs_{t+1})||²
    """

    def __init__(self, latent_dim: int = 128, act_dim: int = 6,
                 hidden_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.act_dim = act_dim

        self.encoder = CNNEncoder(latent_dim)
        self.decoder = CNNDecoder(latent_dim)
        self.transition = TransitionModel(latent_dim, act_dim, hidden_dim)

    def reset(self):
        """Reset transition model hidden state."""
        self.transition.reset_hidden()

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode pixel obs to latent. obs: (batch, 3, 64, 64) → (batch, latent_dim)"""
        return self.encoder(obs)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to pixel obs. z: (batch, latent_dim) → (batch, 3, 64, 64)"""
        return self.decoder(z)

    def predict_next_latent(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Predict next latent from current latent + action.
        z: (batch, latent_dim), a: (batch, act_dim) → (batch, latent_dim)"""
        return self.transition(z, a)

    def compute_losses(self, obs_seq: torch.Tensor, act_seq: torch.Tensor):
        """Compute training losses on a sequence.

        Args:
            obs_seq: (batch, T, 3, 64, 64) — pixel observation sequence
            act_seq: (batch, T-1, act_dim) — action sequence

        Returns:
            dict with 'recon_loss', 'trans_loss', 'total_loss'
        """
        B, T = obs_seq.shape[:2]
        device = obs_seq.device

        # Encode all observations
        obs_flat = obs_seq.reshape(B * T, 3, 64, 64)
        z_flat = self.encoder(obs_flat)
        z_all = z_flat.reshape(B, T, self.latent_dim)

        # Reconstruction loss (all timesteps)
        recon_flat = self.decoder(z_flat)
        recon_loss = nn.functional.mse_loss(recon_flat, obs_flat)

        # Transition loss (predict z_{t+1} from z_t, a_t)
        self.transition.reset_hidden(B, device)
        trans_loss = torch.tensor(0.0, device=device)
        for t in range(T - 1):
            z_pred = self.transition(z_all[:, t], act_seq[:, t])
            # Stop gradient on target (encoder learns from recon, not transition)
            z_target = z_all[:, t + 1].detach()
            trans_loss = trans_loss + nn.functional.mse_loss(z_pred, z_target)
        trans_loss = trans_loss / max(T - 1, 1)

        total = recon_loss + trans_loss
        return {
            "recon_loss": recon_loss,
            "trans_loss": trans_loss,
            "total_loss": total,
        }

    # ─── Inference API (for drift detection) ──────────────────────

    @torch.no_grad()
    def encode_np(self, pixels: np.ndarray) -> np.ndarray:
        """Encode pixels to latent (numpy API).
        pixels: (3, 64, 64) float32 [0,1] → (latent_dim,) float32"""
        device = next(self.parameters()).device
        x = torch.as_tensor(pixels, dtype=torch.float32, device=device).unsqueeze(0)
        z = self.encoder(x).squeeze(0)
        return z.cpu().numpy()

    @torch.no_grad()
    def predict_next_latent_np(self, z: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Predict next latent (numpy API).
        z: (latent_dim,), action: (act_dim,) → (latent_dim,)"""
        device = next(self.parameters()).device
        z_t = torch.as_tensor(z, dtype=torch.float32, device=device).unsqueeze(0)
        a_t = torch.as_tensor(action, dtype=torch.float32, device=device).unsqueeze(0)
        z_next = self.transition(z_t, a_t).squeeze(0)
        return z_next.cpu().numpy()

    @torch.no_grad()
    def prediction_error(self, pixels: np.ndarray, action: np.ndarray,
                          next_pixels: np.ndarray) -> float:
        """Compute PE in latent space (primary metric for drift detection).

        PE = ||z_pred_{t+1} - z_actual_{t+1}||²

        This is the vision analogue of v3's ForwardDynamicsModel.prediction_error().

        Args:
            pixels: current frame (3, 64, 64) float32 [0,1]
            action: action taken (act_dim,)
            next_pixels: next frame (3, 64, 64) float32 [0,1]

        Returns:
            float: MSE in latent space
        """
        device = next(self.parameters()).device

        # Encode current obs → predict next latent
        z_t = torch.as_tensor(pixels, dtype=torch.float32, device=device).unsqueeze(0)
        z_t_enc = self.encoder(z_t)
        a_t = torch.as_tensor(action, dtype=torch.float32, device=device).unsqueeze(0)
        z_next_pred = self.transition(z_t_enc, a_t)

        # Encode actual next obs
        z_next_actual = torch.as_tensor(
            next_pixels, dtype=torch.float32, device=device
        ).unsqueeze(0)
        z_next_actual = self.encoder(z_next_actual)

        # MSE in latent space
        pe = torch.mean((z_next_pred - z_next_actual) ** 2).item()
        return pe

    @torch.no_grad()
    def reconstruction_error(self, pixels: np.ndarray) -> float:
        """Compute reconstruction error (secondary metric).
        ||decode(encode(obs)) - obs||²"""
        device = next(self.parameters()).device
        x = torch.as_tensor(pixels, dtype=torch.float32, device=device).unsqueeze(0)
        z = self.encoder(x)
        recon = self.decoder(z)
        return torch.mean((recon - x) ** 2).item()
