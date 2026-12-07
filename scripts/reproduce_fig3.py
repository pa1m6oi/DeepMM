from __future__ import annotations

import argparse
import csv
from pathlib import Path

from benchmark_baselines import SOLVERS, SAMPLES_PER_CONFIGURATION

import numpy as np
import torch

from infer import PACKAGE_ROOT, load_model
from deep_mm.common.channel import sample_channels
from deep_mm.common.config import FixedMIMOConfig
from deep_mm.common.metrics import batched_secrecy_rate_torch, secrecy_rate_np


MAX_DEPTH = 16


@torch.inference_mode()
def deepmm_rates(H, G, config, device):
    Ht, Gt = (torch.as_tensor(x, dtype=torch.complex64, device=device) for x in (H, G))
    result = []
    for depth in range(MAX_DEPTH + 1):
        name = f"deep_mm_nt4_nr4_ne2_L{max(1, depth):02}.pt"
        model, _ = load_model(
            PACKAGE_ROOT / "checkpoints" / name, device, require_paper_checkpoint=True
        )
        rates = []
        for h, g in zip(Ht.split(1000), Gt.split(1000)):
            Q, _ = model(h, g, config.Pt, inference_layers=depth)
            rates.append(batched_secrecy_rate_torch(h, g, Q).cpu().numpy())
        result.append(float(np.concatenate(rates).mean(dtype=np.float64)))
    return result


def baseline_rates(H, G, config, method):
    solve, options = SOLVERS[method]
    initial_covariance = (config.Pt / config.Nt) * np.eye(config.Nt, dtype=np.complex128)
    totals = np.zeros(MAX_DEPTH + 1)
    for h, g in zip(H, G):
        _, trace = solve(h, g, config.Pt, **options)
        rates = list(trace["rates"])
        if method != "SCA":
            rates.insert(0, secrecy_rate_np(h, g, initial_covariance))
        rates = rates[:MAX_DEPTH + 1]
        rates.extend([rates[-1]] * (MAX_DEPTH + 1 - len(rates)))
        totals += rates
    return totals / len(H)


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the DeepMM, SCA, PGD and MM curves from Fig. 3."
    )
    parser.add_argument("--device", default="cpu", help="Device for DeepMM inference.")
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_CONFIGURATION)
    parser.add_argument("--output", type=Path, default=Path("results/fig3.csv"))
    args = parser.parse_args()
    if not 1 <= args.samples <= SAMPLES_PER_CONFIGURATION:
        parser.error("--samples must be in [1, 10000]")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = FixedMIMOConfig(seed=2488)
    H, G = sample_channels(np.random.RandomState(config.seed), config, SAMPLES_PER_CONFIGURATION)
    H, G = H[:args.samples], G[:args.samples]

    results = {"DeepMM": deepmm_rates(H, G, config, args.device)}
    for method in SOLVERS:
        print("Evaluating {}".format(method), flush=True)
        results[method] = baseline_rates(H, G, config, method)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "depth", "samples", "mean_rate_bps_per_hz"])
        for method, rates in results.items():
            writer.writerows((method, depth, args.samples, rate) for depth, rate in enumerate(rates))

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for (method, rates), marker in zip(results.items(), ("o", "s", "^", "D")):
        ax.plot(range(MAX_DEPTH + 1), rates, marker=marker, markevery=2, label=method)
    ax.set(xlabel="Layers / iterations", ylabel="Mean secrecy rate (bps/Hz)",
           xticks=range(0, MAX_DEPTH + 1, 2))
    ax.grid(alpha=0.22)
    ax.legend()
    fig.savefig(args.output.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Wrote 4 curves to {} and its companion PNG".format(args.output))


if __name__ == "__main__":
    main()
