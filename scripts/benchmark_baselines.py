from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

# Match the thread limits of the antenna-sweep workers before importing NumPy.
for variable in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
import torch

from infer import PACKAGE_ROOT
from deep_mm.common.channel import sample_channels
from deep_mm.common.config import FixedMIMOConfig
from deep_mm.common.metrics import secrecy_rate_np
from deep_mm.solvers.mm import numpy_mm
from deep_mm.solvers.pgd import numpy_pgd
from deep_mm.solvers.sca import run_sca


SAMPLES_PER_CONFIGURATION = 10000
SOLVERS = {
    "SCA": (run_sca, dict(max_iter=100, tol=1e-4)),
    "PGD": (numpy_pgd, dict(
        max_iter=100, tol=1e-5, gamma_u=2.0, beta0=0.01, alpha0=0.2,
        momentum_decay=0.5, stop_window=5, return_trace=True,
    )),
    "MM": (numpy_mm, dict(max_iter=100, tol=1e-6)),
}


def benchmark_solvers(nt, nr, samples, methods):
    # Baseline antenna-sweep seeds were generated independently of DeepMM retiming.
    config = FixedMIMOConfig(nt, nr, Ne=2, snr_db=15.0, seed=2084 + 100 * nt + nr)
    H, G = sample_channels(
        np.random.RandomState(config.seed), config, SAMPLES_PER_CONFIGURATION
    )
    for method in methods:
        solve, options = SOLVERS[method]
        solve(H[0], G[0], config.Pt, **options)
        cpu_times, wall_times, iterations, rates = [], [], [], []
        for h, g in zip(H[:samples], G[:samples]):
            start_wall, start_cpu = perf_counter(), process_time()
            Q, trace = solve(h, g, config.Pt, **options)
            cpu_times.append(process_time() - start_cpu)
            wall_times.append(perf_counter() - start_wall)
            iterations.append(trace["iterations"])
            rates.append(secrecy_rate_np(h, g, Q))
        yield [
            *config.dimensions, config.seed, method, samples,
            mean(iterations), mean(rates), 1000 * mean(cpu_times), 1000 * mean(wall_times),
        ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the traditional optimization baselines from Table 1."
    )
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_CONFIGURATION)
    parser.add_argument("--methods", nargs="+", choices=SOLVERS, default=tuple(SOLVERS))
    parser.add_argument("--output", type=Path, default=Path("results/table1_baselines.csv"))
    args = parser.parse_args()
    if not 1 <= args.samples <= SAMPLES_PER_CONFIGURATION:
        parser.error("--samples must be in [1, 10000]")
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must contain distinct names")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (PACKAGE_ROOT / "reference/table1_deepmm.csv").open(newline="") as stream:
        configurations = [(int(row["Nt"]), int(row["Nr"])) for row in csv.DictReader(stream)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "Nt", "Nr", "Ne", "seed", "method", "samples", "mean_iterations",
            "mean_rate_bps_per_hz", "mean_cpu_ms", "mean_wall_ms",
        ])
        for nt, nr in configurations:
            writer.writerows(benchmark_solvers(nt, nr, args.samples, args.methods))



if __name__ == "__main__":
    main()
