from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean
from time import process_time

from benchmark_baselines import SOLVERS, SAMPLES_PER_CONFIGURATION, benchmark_solvers

import numpy as np
import torch

from infer import PACKAGE_ROOT, load_model
from deep_mm.common.channel import sample_channels
from deep_mm.common.config import FixedMIMOConfig


@torch.no_grad()
def benchmark_deepmm(model, config, samples):
    H, G = sample_channels(
        np.random.RandomState(config.seed), config, SAMPLES_PER_CONFIGURATION
    )
    cpu_times = []
    for index, (h, g) in enumerate(zip(H[:samples], G[:samples])):
        ht, gt = (torch.as_tensor(x, dtype=torch.complex64).unsqueeze(0) for x in (h, g))
        if index == 0:
            model(ht, gt, config.Pt, inference_layers=6)
        start_cpu = process_time()
        model(ht, gt, config.Pt, inference_layers=6)
        cpu_times.append(process_time() - start_cpu)
    return 1000 * mean(cpu_times)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark SCA, PGD, MM and DeepMM using the configurations of Table 1."
    )
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_CONFIGURATION)
    parser.add_argument("--output", type=Path, default=Path("results/table1.csv"))
    args = parser.parse_args()
    if not 1 <= args.samples <= SAMPLES_PER_CONFIGURATION:
        parser.error("--samples must be in [1, 10000]")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, _ = load_model(
        PACKAGE_ROOT / "checkpoints/deep_mm_nt4_nr4_ne2_L06.pt", require_paper_checkpoint=True
    )
    with (PACKAGE_ROOT / "reference/table1_deepmm.csv").open(newline="") as stream:
        configurations = list(csv.DictReader(stream))

    rows = []
    for row in configurations:
        config = FixedMIMOConfig(int(row["Nt"]), int(row["Nr"]), seed=int(row["seed"]))
        print("Timing Nt={}, Nr={}".format(config.Nt, config.Nr), flush=True)
        baseline_times = [
            cpu_ms for *_, cpu_ms, wall_ms in benchmark_solvers(
                config.Nt, config.Nr, args.samples, SOLVERS
            )
        ]
        deepmm_time = benchmark_deepmm(model, config, args.samples)
        rows.append([*config.dimensions, args.samples, *baseline_times, deepmm_time])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Nt", "Nr", "Ne", "samples", "SCA_cpu_ms", "PGD_cpu_ms",
                         "MM_cpu_ms", "DeepMM_cpu_ms"])
        writer.writerows(rows)
    print("Wrote {} configurations to {}".format(len(rows), args.output))


if __name__ == "__main__":
    main()
