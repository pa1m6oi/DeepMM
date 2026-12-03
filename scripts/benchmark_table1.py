from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np
import torch

from infer import PACKAGE_ROOT, load_model
from deep_mm.common.channel import sample_channels
from deep_mm.common.config import FixedMIMOConfig


def main():
    parser = argparse.ArgumentParser(description="Benchmark DeepMM using the configurations of Table 1.")
    parser.add_argument("--samples", type=int, default=10000,
                        help="Number of channels per configuration (use a small value for a smoke run).")
    parser.add_argument("--output", type=Path, default=Path("results/table1_deepmm.csv"))
    args = parser.parse_args()
    if not 1 <= args.samples <= 10000:
        parser.error("--samples must be in [1, 10000]")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, _ = load_model(
        PACKAGE_ROOT / "checkpoints/deep_mm_nt4_nr4_ne2_L06.pt", require_paper_checkpoint=True
    )
    with (PACKAGE_ROOT / "reference/table1_deepmm.csv").open(newline="") as stream:
        configs = list(csv.DictReader(stream))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream, torch.no_grad():
        writer = csv.writer(stream)
        writer.writerow(["Nt", "Nr", "Ne", "seed", "samples", "depth",
                         "mean_cpu_ms", "mean_wall_ms"])
        for row in configs:
            cfg = FixedMIMOConfig(int(row["Nt"]), int(row["Nr"]), seed=int(row["seed"]))
            H, G = sample_channels(np.random.RandomState(cfg.seed), cfg, 10000)
            cpu_times, wall_times = [], []
            for index, (h, g) in enumerate(zip(H[:args.samples], G[:args.samples])):
                ht, gt = (torch.as_tensor(x, dtype=torch.complex64).unsqueeze(0) for x in (h, g))
                if index == 0:
                    model(ht, gt, cfg.Pt, inference_layers=6)
                start_wall, start_cpu = perf_counter(), process_time()
                model(ht, gt, cfg.Pt, inference_layers=6)
                cpu_times.append(process_time() - start_cpu)
                wall_times.append(perf_counter() - start_wall)
            writer.writerow([*cfg.dimensions, cfg.seed, args.samples, 6,
                             1000 * mean(cpu_times), 1000 * mean(wall_times)])


if __name__ == "__main__":
    main()
