"""Train RSSM world model: collect pixel trajectories → train encoder + transition.

Two phases:
    1. Collect trajectories: run PPO (from v3) in MuJoCo env, render each frame
    2. Train RSSM: reconstruction + transition loss on collected sequences

Usage:
    python train_rssm.py --env HalfCheetah --episodes 50 --epochs 100
    python train_rssm.py --env Walker2d --episodes 50 --epochs 100
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'project_GRTA_v3'))

import argparse
import numpy as np
import torch
from pathlib import Path
from stable_baselines3 import PPO

from vision_env import make_vision_env
from rssm import MiniRSSM


# ─── Phase 1: Collect pixel trajectories ─────────────────────────

def collect_pixel_trajectories(env_name: str, n_episodes: int = 50,
                                max_steps: int = 1000, seed_base: int = 0,
                                img_size: tuple = (64, 64)) -> dict:
    """Collect pixel + action trajectories using v3's pretrained PPO.

    Returns:
        dict with:
            'pixel_sequences': list of (T, 3, H, W) float32 arrays
            'action_sequences': list of (T-1, act_dim) float32 arrays
            'episode_lengths': list of int
    """
    from src.shared.environments import get_env_config

    cfg = get_env_config(env_name)
    models_dir = os.path.join(os.path.dirname(__file__), '..', '..',
                               'project_GRTA_v2', 'results', 'models')
    ppo_path = os.path.join(models_dir, env_name, 'ppo.zip')

    if not os.path.exists(ppo_path):
        raise FileNotFoundError(f"PPO model not found: {ppo_path}")

    # PPO is MLP-based → CPU is faster and avoids MPS float64 issues
    ppo = PPO.load(ppo_path, device="cpu")

    pixel_sequences = []
    action_sequences = []
    episode_lengths = []

    for ep in range(n_episodes):
        env = make_vision_env(env_name, img_size=img_size)
        obs, _ = env.reset(seed=seed_base + ep)

        pixels_list = [env.get_pixels()]  # first frame
        actions_list = []

        for step in range(max_steps):
            action, _ = ppo.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            pixels_list.append(env.get_pixels())
            actions_list.append(action.astype(np.float32))

            if terminated or truncated:
                break

        env.close()

        # Stack into arrays
        pixel_seq = np.stack(pixels_list, axis=0)     # (T, 3, H, W)
        action_seq = np.stack(actions_list, axis=0)    # (T-1, act_dim)
        pixel_sequences.append(pixel_seq)
        action_sequences.append(action_seq)
        episode_lengths.append(len(pixels_list))

        if (ep + 1) % 10 == 0:
            print(f"  Collected {ep + 1}/{n_episodes} episodes "
                  f"(last length: {len(pixels_list)} steps)")

    return {
        "pixel_sequences": pixel_sequences,
        "action_sequences": action_sequences,
        "episode_lengths": episode_lengths,
    }


# ─── Phase 2: Train RSSM ─────────────────────────────────────────

class SequenceDataset(torch.utils.data.Dataset):
    """Dataset of fixed-length subsequences from collected trajectories."""

    def __init__(self, pixel_sequences: list, action_sequences: list,
                 seq_len: int = 50):
        self.seq_len = seq_len
        self.segments = []

        for pixel_seq, action_seq in zip(pixel_sequences, action_sequences):
            T = pixel_seq.shape[0]
            # Extract overlapping subsequences
            for start in range(0, T - seq_len, seq_len // 2):
                end = start + seq_len
                if end > T:
                    break
                obs_seg = pixel_seq[start:end]        # (seq_len, 3, H, W)
                act_seg = action_seq[start:end - 1]    # (seq_len - 1, act_dim)
                self.segments.append((obs_seg, act_seg))

        print(f"  Dataset: {len(self.segments)} segments of length {seq_len}")

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        obs, act = self.segments[idx]
        return torch.as_tensor(obs, dtype=torch.float32), \
               torch.as_tensor(act, dtype=torch.float32)


def train_rssm(env_name: str, data: dict, latent_dim: int = 128,
               hidden_dim: int = 256, seq_len: int = 50,
               batch_size: int = 16, epochs: int = 100,
               lr: float = 1e-4, save_dir: str = None):
    """Train MiniRSSM with two-phase training.

    Phase A (epochs // 2): Train encoder + decoder only (reconstruction).
        → Stabilizes latent space before transition learning.
    Phase B (epochs // 2): Freeze encoder + decoder, train transition only.
        → Fixed latent targets, no moving-target problem.

    This fixes the instability where encoder updates shift transition targets.
    """
    from src.shared.environments import get_env_config
    cfg = get_env_config(env_name)
    act_dim = cfg["act_dim"]

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Training on device: {device}")

    # Model
    model = MiniRSSM(latent_dim=latent_dim, act_dim=act_dim,
                      hidden_dim=hidden_dim).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"MiniRSSM parameters: {n_params:,}")

    # Dataset
    dataset = SequenceDataset(data["pixel_sequences"], data["action_sequences"],
                               seq_len=seq_len)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                          shuffle=True, drop_last=True)

    epochs_a = epochs // 2  # Phase A: reconstruction
    epochs_b = epochs - epochs_a  # Phase B: transition

    history = []

    # ─── Phase A: Encoder + Decoder only ──────────────────────
    print(f"\n  Phase A: Reconstruction only ({epochs_a} epochs)")
    opt_a = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.decoder.parameters()),
        lr=lr)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, epochs_a)
    best_recon = float('inf')

    for epoch in range(epochs_a):
        model.train()
        epoch_recon = 0.0
        n_batches = 0

        for obs_batch, act_batch in loader:
            obs_batch = obs_batch.to(device)
            B, T = obs_batch.shape[:2]

            # Encode + decode all frames
            obs_flat = obs_batch.reshape(B * T, 3, 64, 64)
            z_flat = model.encoder(obs_flat)
            recon_flat = model.decoder(z_flat)
            recon_loss = torch.nn.functional.mse_loss(recon_flat, obs_flat)

            opt_a.zero_grad()
            recon_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt_a.step()

            epoch_recon += recon_loss.item()
            n_batches += 1

        sched_a.step()
        avg_recon = epoch_recon / max(n_batches, 1)
        history.append({"epoch": epoch, "phase": "A", "recon": avg_recon, "trans": 0.0})

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    A-{epoch + 1:3d}/{epochs_a}: recon={avg_recon:.6f}  "
                  f"lr={sched_a.get_last_lr()[0]:.2e}")

        if avg_recon < best_recon:
            best_recon = avg_recon

    print(f"  Phase A done. Best recon: {best_recon:.6f}")

    # ─── Phase B: Transition only (encoder frozen) ────────────
    print(f"\n  Phase B: Transition only ({epochs_b} epochs, encoder frozen)")

    # Freeze encoder + decoder
    for p in model.encoder.parameters():
        p.requires_grad = False
    for p in model.decoder.parameters():
        p.requires_grad = False

    opt_b = torch.optim.Adam(model.transition.parameters(), lr=lr)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, epochs_b)
    best_trans = float('inf')

    for epoch in range(epochs_b):
        model.train()
        epoch_trans = 0.0
        n_batches = 0

        for obs_batch, act_batch in loader:
            obs_batch = obs_batch.to(device)
            act_batch = act_batch.to(device)
            B, T = obs_batch.shape[:2]

            # Encode all frames (no grad — encoder frozen)
            with torch.no_grad():
                obs_flat = obs_batch.reshape(B * T, 3, 64, 64)
                z_all = model.encoder(obs_flat).reshape(B, T, latent_dim)

            # Transition prediction loop
            model.transition.reset_hidden(B, device)
            trans_loss = torch.tensor(0.0, device=device)
            for t in range(T - 1):
                z_pred = model.transition(z_all[:, t].detach(), act_batch[:, t])
                z_target = z_all[:, t + 1].detach()
                trans_loss = trans_loss + torch.nn.functional.mse_loss(z_pred, z_target)
            trans_loss = trans_loss / max(T - 1, 1)

            opt_b.zero_grad()
            trans_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.transition.parameters(), 100.0)
            opt_b.step()

            epoch_trans += trans_loss.item()
            n_batches += 1

        sched_b.step()
        avg_trans = epoch_trans / max(n_batches, 1)
        history.append({"epoch": epochs_a + epoch, "phase": "B",
                        "recon": best_recon, "trans": avg_trans})

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    B-{epoch + 1:3d}/{epochs_b}: trans={avg_trans:.6f}  "
                  f"lr={sched_b.get_last_lr()[0]:.2e}")

        if avg_trans < best_trans:
            best_trans = avg_trans
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                torch.save(model.state_dict(),
                           os.path.join(save_dir, f"rssm_{env_name}.pt"))

    # Unfreeze for inference (optional)
    for p in model.encoder.parameters():
        p.requires_grad = True
    for p in model.decoder.parameters():
        p.requires_grad = True

    print(f"  Phase B done. Best trans: {best_trans:.6f}")

    # Save final model + metadata
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        torch.save(model.state_dict(),
                   os.path.join(save_dir, f"rssm_{env_name}_final.pt"))
        np.savez(os.path.join(save_dir, f"rssm_{env_name}_meta.npz"),
                 latent_dim=latent_dim, hidden_dim=hidden_dim,
                 act_dim=act_dim, epochs=epochs,
                 best_recon=best_recon, best_trans=best_trans,
                 history_recon=[h["recon"] for h in history],
                 history_trans=[h["trans"] for h in history])
        print(f"  Model saved to {save_dir}/rssm_{env_name}*.pt")

    return model


# ─── CLI ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train RSSM world model")
    parser.add_argument("--env", type=str, default="HalfCheetah",
                        choices=["HalfCheetah", "Walker2d", "Hopper", "Ant"])
    parser.add_argument("--episodes", type=int, default=50,
                        help="Number of episodes to collect for training")
    parser.add_argument("--max-steps", type=int, default=1000,
                        help="Max steps per collection episode")
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=50,
                        help="Training subsequence length")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-collect", action="store_true",
                        help="Skip collection if data already saved")
    args = parser.parse_args()

    img_size = (args.img_size, args.img_size)
    save_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'models',
                             args.env)

    # Phase 1: Collect
    data_path = os.path.join(save_dir, f"pixel_trajectories_{args.env}.npz")

    if args.skip_collect and os.path.exists(data_path):
        print(f"Loading cached trajectories from {data_path}")
        raw = np.load(data_path, allow_pickle=True)
        data = {
            "pixel_sequences": [x.astype(np.float32) for x in raw["pixel_sequences"]],
            "action_sequences": [x.astype(np.float32) for x in raw["action_sequences"]],
            "episode_lengths": [int(x) for x in raw["episode_lengths"]],
        }
    else:
        print(f"Phase 1: Collecting {args.episodes} episodes from {args.env}...")
        data = collect_pixel_trajectories(
            args.env, n_episodes=args.episodes, max_steps=args.max_steps,
            seed_base=args.seed, img_size=img_size)

        # Save collected data (pixel_sequences can be large!)
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(data_path,
                            pixel_sequences=np.array(data["pixel_sequences"],
                                                     dtype=object),
                            action_sequences=np.array(data["action_sequences"],
                                                      dtype=object),
                            episode_lengths=np.array(data["episode_lengths"]))
        total_frames = sum(data["episode_lengths"])
        print(f"  Saved {total_frames} total frames to {data_path}")

    # Phase 2: Train
    print(f"\nPhase 2: Training RSSM (latent={args.latent_dim}, "
          f"hidden={args.hidden_dim})...")
    model = train_rssm(
        args.env, data,
        latent_dim=args.latent_dim, hidden_dim=args.hidden_dim,
        seq_len=args.seq_len, batch_size=args.batch_size,
        epochs=args.epochs, lr=args.lr, save_dir=save_dir)

    # Quick validation: PE on a clean frame
    print("\nValidation: computing PE on a few clean frames...")
    model.eval()
    env = make_vision_env(args.env, img_size=img_size)
    from stable_baselines3 import PPO as PPO_
    ppo_path = os.path.join(os.path.dirname(__file__), '..', '..',
                             'project_GRTA_v2', 'results', 'models',
                             args.env, 'ppo.zip')
    ppo = PPO_.load(ppo_path, device="cpu")

    obs, _ = env.reset(seed=999)
    model.transition.reset_hidden(1, next(model.parameters()).device)
    pes = []
    for step in range(100):
        action, _ = ppo.predict(obs, deterministic=True)
        pixels = env.get_pixels()
        obs, _, term, trunc, _ = env.step(action)
        next_pixels = env.get_pixels()
        pe = model.prediction_error(pixels, action, next_pixels)
        pes.append(pe)
        if term or trunc:
            break
    env.close()

    pes = np.array(pes)
    print(f"  Clean PE: mean={pes.mean():.6f}  std={pes.std():.6f}  "
          f"min={pes.min():.6f}  max={pes.max():.6f}")
    print("Done!")


if __name__ == "__main__":
    main()
