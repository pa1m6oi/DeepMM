# DeepMM

**Revisiting Optimal MIMO Secure Beamforming: A Low-Complexity GNN-Enabled Deep Unfolding Method**

Yiqing Li, Ruijie Huang, Miao Jiang, and Guangchi Zhang. Submitted to ICASSP 2027.

DeepMM predicts one scalar control parameter per unfolded layer for covariance design in the fixed-antenna, ideal-CSI MIMO wiretap channel. This repository provides the DeepMM checkpoints, evaluation scripts for the configurations in Fig. 3 and Table 1.
<!-- , and the SCA, PGD, and MM optimization baselines. -->

## Install and run

The paper environment used Python 3.8.20 and PyTorch 2.4.0. Run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python scripts/infer.py
```

The example uses the formal six-layer checkpoint on one seeded channel and prints the training and inference depths, secrecy rate, covariance diagnostics, and layerwise control values.

## Checkpoints and paper results

| Paper result | Training depth | Inference depth | Checkpoint |
| --- | --- | --- | --- |
| Fig. 3, DeepMM curve | Separate training for each depth from 1 to 16 | Full depth of each corresponding model | `L01` through `L16` |
| Table 1, DeepMM CPU times | 6 | 6 for all 11 antenna configurations | `L06` |

The models use the `(Nt, Nr, Ne) = (4, 4, 2)` training setting at 15 dB. The training configuration records 50,000 generated channels with an 80/20 split, batch size 200, learning rate 0.005, and a maximum of 100 epochs with validation-based early stopping.

The manifest records the checkpoint epoch and the SHA-256 for each weight file, including the retraining settings for L05 and L11. See [checkpoints/manifest.json](checkpoints/manifest.json).

### Reproduce Fig. 3 and Table 1

Run these commands from the repository root after installing the requirements.

```bash
python scripts/reproduce_fig3.py
python scripts/benchmark_table1.py
```

Both commands cover DeepMM, SCA, PGD, and MM under 10,000 test channels by default. Add `--samples 2` to either command for a quick run. Use `--output` to save quick runs under a different name. Full runs with SCA can take several hours or longer.

- **Fig. 3** writes four mean secrecy rate curves to `results/fig3.csv` and `results/fig3.png`. The script uses the original test channels with seed 2488 and budgets 0 through 16. Budget 0 evaluates the equal-power initial covariance. After a solver stops early, the curve repeats its last recorded rate. `--device cuda` enables GPU inference for DeepMM.
- **Table 1** writes `results/table1.csv` with the four mean CPU time columns in milliseconds for all 11 antenna configurations at 15 dB and `Ne = 2`. DeepMM runs six layers with the original retiming seeds. SCA, PGD, and MM share the original baseline seeds `2084 + 100 * Nt + Nr`. CPU timing uses one thread and one untimed warmup per method and configuration. Measured times depend on the machine and execution environment.

### Traditional optimization baselines

| Baseline | Entry point | Source |
| --- | --- | --- |
| SCA (successive convex approximation) | `deep_mm.solvers.sca.run_sca` | Cumanan et al., IEEE TVT, 2014 ([DOI](https://doi.org/10.1109/TVT.2013.2285244)) |
| PGD (projected gradient descent) | `deep_mm.solvers.pgd.numpy_pgd` | Mukherjee et al., IEEE WCL, 2022 ([DOI](https://doi.org/10.1109/LWC.2021.3128331)). The Python port credits the [authors' MATLAB code](https://github.com/tranlenam/UniqueSolutionMIMOWiretap/tree/aa8efe0d160c0729c4c2e6bdb321aeac9f4b4084/code) and includes its [MIT license](licenses/pgd-upstream.txt). |
| MM (majorization-minimization) | `deep_mm.solvers.mm.numpy_mm` | Water-filling MM implementation used for the paper's benchmark |

For baseline-only measurements, `python scripts/benchmark_baselines.py --samples 2` writes per-method mean iterations, secrecy rate, CPU time, and wall time to `results/table1_baselines.csv`. SCA uses CVXPY and SCS.

The [baseline timing table](tables/baseline_timing.pdf) summarizes the original Table 1 experiment records for SCA, PGD, and MM over both antenna sweeps. Each method and configuration uses 10,000 channel realizations. The table reports the mean number of recorded outer iterations before termination, including early stops, the aggregate CPU time per recorded outer iteration, and the mean total CPU time per channel. CPU time per recorded iteration is the sum of solver CPU times divided by the sum of recorded outer iterations. The [LaTeX source](tables/baseline_timing.tex) is provided alongside the PDF.

## License

This project is released under the [MIT License](LICENSE).
