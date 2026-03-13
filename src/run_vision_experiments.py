"""Main experiment runner for Project D — vision-based drift detection.

Tests whether the sigmoid detection threshold (ε*) and sinusoidal blindness
generalize from v3's MLP world model to a vision-based RSSM.

Experiment matrix:
    Environments: HalfCheetah, Walker2d
    Drift profiles: linear, sinusoidal
    ε values: 16 intensities (same grid as v3, + calibrated range)
    Drift type: brightness (primary), tint (ablation)
    Detectors: Doubt Index, Percentile 95, Variance Monitor (from v3)
    Seeds: 10 per condition
    Episodes: 4 per seed

Design mirrors v3/src/ablation/run_ablation.py for direct comparison.

Usage:
    python run_vision_experiments.py --env HalfCheetah --phase calibration
    python run_vision_experiments.py --env HalfCheetah --phase full
    python run_vision_experiments.py --phase all
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'project_GRTA_v3'))

import argparse
import json
import time
import numpy as np
import torch
from multiprocessing import Pool
from pathlib import Path
from stable_baselines3 import PPO

from vision_env import make_vision_env
from pixel_drift import PixelDriftWrapper
from rssm import MiniRSSM
from src.shared.environments import get_env_config

# Detectors from v3 (reuse directly)
from src.detectors.doubt_index import DoubtIndexDetector
from src.detectors.percentile_threshold import PercentileThresholdDetector
from src.detectors.variance_monitor import VarianceMonitorDetector


# ─── Constants ────────────────────────────────────────────────────

DRIFT_START = 300
TOTAL_STEPS = 1000

# Same ε grid as v3 + ε=0 FPR control
# Post-calibration ε grid for pixel brightness drift.
# Saturation at ε ≥ 0.005 (pixel clips to white).
# Focus on 0.00005 - 0.005 for the sigmoid transition zone.
DRIFT_INTENSITIES = [
    0.0,         # FPR control
    0.00001, 0.00005, 0.0001, 0.00015, 0.0002, 0.0003,
    0.0005, 0.0007, 0.001, 0.0015, 0.002, 0.003, 0.005,
    0.01, 0.05,  # saturation zone (interesting to characterize)
]

# Calibration grid (broad range)
PIXEL_INTENSITIES_CALIBRATION = [
    0.0, 0.00001, 0.00005, 0.0001, 0.0005, 0.001,
    0.005, 0.01, 0.05, 0.1,
]

DETECTOR_CONFIGS = {
    # Tighter thresholds for vision PE (higher noise floor than v3 MLP)
    "doubt_z5_w10": {
        "class": DoubtIndexDetector,
        "kwargs": {"z_threshold": 5.0, "window_size": 10, "warmup": 50},
    },
    "percentile_99": {
        "class": PercentileThresholdDetector,
        "kwargs": {"percentile": 99.0, "window_size": 10, "warmup": 50},
    },
    "variance_k5": {
        "class": VarianceMonitorDetector,
        "kwargs": {"var_window": 50, "k_threshold": 5.0, "warmup": 50, "consecutive": 10},
    },
    # Also keep original v3 params for comparison
    "doubt_z3_w5": {
        "class": DoubtIndexDetector,
        "kwargs": {"z_threshold": 3.0, "window_size": 5, "warmup": 50},
    },
    "percentile_95": {
        "class": PercentileThresholdDetector,
        "kwargs": {"percentile": 95.0, "window_size": 5, "warmup": 50},
    },
}

ENVS = ["HalfCheetah", "Walker2d"]
N_SEEDS = 10
N_EPISODES_PER_SEED = 4


# ─── Single episode runner ───────────────────────────────────────

def run_vision_episode(env_name: str, intensity: float, profile: str,
                       seed: int, episode_idx: int,
                       drift_type: str = "brightness",
                       drift_region: str = "full",
                       img_size: tuple = (64, 64),
                       models_dir: str = None) -> dict:
    """Run a single vision drift detection episode.

    Returns dict with detection results for each detector.
    """
    if models_dir is None:
        models_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'models')

    v3_models = os.path.join(os.path.dirname(__file__), '..', '..',
                              'project_GRTA_v2', 'results', 'models')

    # Load PPO (state-based) — CPU avoids MPS float64 issues
    ppo = PPO.load(os.path.join(v3_models, env_name, 'ppo.zip'), device="cpu")

    # Load RSSM
    cfg = get_env_config(env_name)
    rssm_meta = np.load(os.path.join(models_dir, env_name, f"rssm_{env_name}_meta.npz"))
    latent_dim = int(rssm_meta["latent_dim"])
    hidden_dim = int(rssm_meta["hidden_dim"])
    act_dim = int(rssm_meta["act_dim"])

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    rssm = MiniRSSM(latent_dim=latent_dim, act_dim=act_dim,
                     hidden_dim=hidden_dim).to(device)
    rssm.load_state_dict(torch.load(
        os.path.join(models_dir, env_name, f"rssm_{env_name}.pt"),
        map_location=device, weights_only=True))
    rssm.eval()

    # Create drifted vision env
    base_env = make_vision_env(env_name, img_size=img_size)
    env = PixelDriftWrapper(base_env,
                             drift_intensity=intensity,
                             profile=profile,
                             drift_type=drift_type,
                             drift_region=drift_region)

    obs, _ = env.reset(seed=seed * 100 + episode_idx)

    # Initialize detectors
    detectors = {}
    for name, cfg_det in DETECTOR_CONFIGS.items():
        det = cfg_det["class"](**cfg_det["kwargs"])
        det.reset()
        detectors[name] = det

    # Reset RSSM transition hidden state
    rssm.transition.reset_hidden(1, device)

    # GRU warmup: run first GRU_WARMUP steps without recording PE to detectors.
    # The GRU hidden state starts at zero, causing artificially high PE initially.
    # Without warmup skip, inflated pre-drift baseline masks drift signal.
    GRU_WARMUP = 100  # skip first 100 steps for detector

    # Run episode
    episode_length = 0
    pe_history = []

    for step in range(TOTAL_STEPS):
        action, _ = ppo.predict(obs, deterministic=True)

        # Get current pixel observation (with drift)
        current_pixels = env.get_pixels()

        # Step environment (PPO uses state obs, env renders pixels)
        obs, reward, terminated, truncated, info = env.step(action)

        # Get next pixel observation (with drift)
        next_pixels = env.get_pixels()

        # Compute PE in latent space
        pe = rssm.prediction_error(current_pixels, action, next_pixels)
        pe_history.append(pe)

        # Only feed PE to detectors after GRU warmup
        # Remap step so detector sees step 0 at GRU_WARMUP, drift_start adjusted
        if step >= GRU_WARMUP:
            adjusted_step = step - GRU_WARMUP
            adjusted_drift_start = DRIFT_START - GRU_WARMUP
            for det_name, det in detectors.items():
                det.update(adjusted_step, pe, drift_start=adjusted_drift_start)

        episode_length = step + 1
        if terminated or truncated:
            break

    env.close()

    # Collect results
    result = {
        "env": env_name,
        "intensity": intensity,
        "profile": profile,
        "drift_type": drift_type,
        "drift_region": drift_region,
        "seed": seed,
        "episode": episode_idx,
        "episode_length": episode_length,
    }

    for det_name, det in detectors.items():
        result[f"{det_name}_detected"] = det.detected
        result[f"{det_name}_tta"] = det.tta

    # Store PE stats for diagnostics
    pe_arr = np.array(pe_history)
    pre_pe = pe_arr[:DRIFT_START] if len(pe_arr) > DRIFT_START else pe_arr
    post_pe = pe_arr[DRIFT_START:] if len(pe_arr) > DRIFT_START else np.array([])

    result["pe_mean_pre"] = float(np.mean(pre_pe)) if len(pre_pe) > 0 else 0.0
    result["pe_std_pre"] = float(np.std(pre_pe)) if len(pre_pe) > 0 else 0.0
    result["pe_mean_post"] = float(np.mean(post_pe)) if len(post_pe) > 0 else 0.0
    result["pe_std_post"] = float(np.std(post_pe)) if len(post_pe) > 0 else 0.0

    return result


# ─── Worker for parallel execution ───────────────────────────────

def _worker(args):
    """Wrapper for multiprocessing."""
    return run_vision_episode(**args)


# ─── Experiment phases ────────────────────────────────────────────

def run_calibration(env_name: str, output_dir: str, n_workers: int = 1):
    """Phase 0: Calibration run to find the right ε range for pixel drift.

    Small sweep: 10 ε values × 3 seeds × 2 episodes = 60 episodes per env.
    Purpose: determine ε* range before full sweep.
    """
    print(f"\n{'='*60}")
    print(f"CALIBRATION: {env_name}")
    print(f"{'='*60}")

    tasks = []
    for intensity in PIXEL_INTENSITIES_CALIBRATION:
        for seed in range(3):
            for ep in range(2):
                tasks.append({
                    "env_name": env_name,
                    "intensity": intensity,
                    "profile": "linear",
                    "seed": seed,
                    "episode_idx": ep,
                    "drift_type": "brightness",
                })

    print(f"Total episodes: {len(tasks)}")
    start = time.time()

    if n_workers > 1:
        with Pool(n_workers) as pool:
            results = pool.map(_worker, tasks)
    else:
        results = [_worker(t) for t in tasks]

    elapsed = time.time() - start
    print(f"Completed in {elapsed:.1f}s ({elapsed/len(tasks):.2f}s/ep)")

    # Save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"calibration_{env_name}.json")
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {out_path}")

    # Quick summary
    _print_calibration_summary(results, env_name)
    return results


def run_full_experiment(env_name: str, profile: str, output_dir: str,
                        intensities: list = None, n_workers: int = 1,
                        drift_type: str = "brightness"):
    """Full experiment sweep for one env × one drift profile.

    16 ε values × 10 seeds × 4 episodes × 3 detectors = 1,920 episodes.
    """
    if intensities is None:
        intensities = DRIFT_INTENSITIES

    print(f"\n{'='*60}")
    print(f"FULL SWEEP: {env_name} | {profile} | {drift_type}")
    print(f"{'='*60}")

    tasks = []
    for intensity in intensities:
        for seed in range(N_SEEDS):
            for ep in range(N_EPISODES_PER_SEED):
                tasks.append({
                    "env_name": env_name,
                    "intensity": intensity,
                    "profile": profile,
                    "seed": seed,
                    "episode_idx": ep,
                    "drift_type": drift_type,
                })

    print(f"Total episodes: {len(tasks)}")
    start = time.time()

    if n_workers > 1:
        with Pool(n_workers) as pool:
            results = pool.map(_worker, tasks)
    else:
        results = [_worker(t) for t in tasks]

    elapsed = time.time() - start
    print(f"Completed in {elapsed:.1f}s ({elapsed/len(tasks):.2f}s/ep)")

    # Save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir,
                             f"results_{env_name}_{profile}_{drift_type}.json")
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {out_path}")

    return results


# ─── Analysis helpers ─────────────────────────────────────────────

def _print_calibration_summary(results: list, env_name: str):
    """Print calibration results summary."""
    print(f"\nCalibration Summary for {env_name}:")
    print(f"{'ε':>12} | {'doubt_detect':>12} | {'perc_detect':>12} | {'var_detect':>12}")
    print("-" * 56)

    by_eps = {}
    for r in results:
        eps = r["intensity"]
        if eps not in by_eps:
            by_eps[eps] = []
        by_eps[eps].append(r)

    for eps in sorted(by_eps.keys()):
        rows = by_eps[eps]
        n = len(rows)
        doubt = sum(1 for r in rows if r["doubt_z3_w5_detected"]) / n
        perc = sum(1 for r in rows if r["percentile_95_detected"]) / n
        var = sum(1 for r in rows if r["variance_k3_detected"]) / n
        print(f"{eps:>12.5f} | {doubt:>12.1%} | {perc:>12.1%} | {var:>12.1%}")


def wilson_ci(p, n, z=1.96):
    """Wilson score confidence interval."""
    if n == 0:
        return (0.0, 0.0)
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    spread = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (max(0, center - spread), min(1, center + spread))


# ─── CLI ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Project D: Vision drift detection")
    parser.add_argument("--env", type=str, default="HalfCheetah",
                        choices=["HalfCheetah", "Walker2d", "Hopper", "Ant", "all"])
    parser.add_argument("--phase", type=str, default="calibration",
                        choices=["calibration", "linear", "sinusoidal",
                                 "full", "ablation", "all"])
    parser.add_argument("--drift-type", type=str, default="brightness",
                        choices=["brightness", "noise", "tint"])
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers")
    args = parser.parse_args()

    output_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'experiments')
    envs = ENVS if args.env == "all" else [args.env]

    if args.phase in ("calibration", "all"):
        for env_name in envs:
            run_calibration(env_name, output_dir, n_workers=args.workers)

    if args.phase in ("linear", "full", "all"):
        for env_name in envs:
            run_full_experiment(env_name, "linear", output_dir,
                                n_workers=args.workers, drift_type=args.drift_type)

    if args.phase in ("sinusoidal", "full", "all"):
        for env_name in envs:
            run_full_experiment(env_name, "sinusoidal", output_dir,
                                n_workers=args.workers, drift_type=args.drift_type)

    if args.phase in ("ablation", "all"):
        # Ablation: tint drift (compare with brightness)
        for env_name in envs:
            run_full_experiment(env_name, "linear", output_dir,
                                drift_type="tint", n_workers=args.workers)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
