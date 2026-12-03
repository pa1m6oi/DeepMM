from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from infer import PACKAGE_ROOT, load_model
from deep_mm.common.channel import sample_channels
from deep_mm.common.config import FixedMIMOConfig
from deep_mm.common.metrics import batched_secrecy_rate_torch


def main():
    parser = argparse.ArgumentParser(description="Evaluate DeepMM using the channel and depth settings of Fig. 3.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("results/fig3_deepmm.csv"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = FixedMIMOConfig(seed=2488)
    channels = sample_channels(np.random.RandomState(config.seed), config, 10000)
    H, G = (torch.as_tensor(x, dtype=torch.complex64, device=args.device) for x in channels)
    rows = []
    with torch.inference_mode():
        for depth in range(17):
            name = f"deep_mm_nt4_nr4_ne2_L{max(1, depth):02}.pt"
            model, _ = load_model(
                PACKAGE_ROOT / "checkpoints" / name, args.device, require_paper_checkpoint=True
            )
            rates = []
            for h, g in zip(H.split(1000), G.split(1000)):
                Q, _ = model(h, g, config.Pt, inference_layers=depth)
                rates.append(batched_secrecy_rate_torch(h, g, Q).cpu().numpy())
            mean = float(np.concatenate(rates).mean(dtype=np.float64))
            rows.append((depth, mean))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["depth", "mean_rate_bps_per_hz"])
        writer.writerows(rows)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([row[0] for row in rows], [row[1] for row in rows], marker="o", label="DeepMM")
    ax.set(xlabel="Layers", ylabel="Mean secrecy rate (bps/Hz)")
    ax.legend()
    fig.savefig(args.output.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Wrote {} mean secrecy rates to {}".format(len(rows), args.output))


if __name__ == "__main__":
    main()
