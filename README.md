# DeepMM

**Revisiting Optimal MIMO Secure Beamforming: A Low-Complexity GNN-Enabled Deep Unfolding Method**

Yiqing Li, Ruijie Huang, Miao Jiang, and Guangchi Zhang. Submitted to ICASSP 2027.

DeepMM predicts one scalar control parameter per unfolded layer for covariance design in the fixed-antenna, ideal-CSI MIMO wiretap channel. This repository provides the DeepMM checkpoints, evaluation scripts for the configurations in Fig. 3 and Table 1, and an iterative MM reference implementation.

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

The models use the `(Nt, Nr, Ne) = (4, 4, 2)` training setting at 15 dB. The training configuration records 50,000 generated channels with an 80/20 split, batch size 200, learning rate 0.005, and a maximum of 100 epochs with validation-based early stopping. The manifest records the checkpoint epoch and the SHA-256 for each weight file, including the retraining settings for L05 and L11. See [checkpoints/manifest.json](checkpoints/manifest.json).

### Fig. 3

```bash
python scripts/reproduce_fig3.py
# Optional GPU evaluation
python scripts/reproduce_fig3.py --device cuda
```

The script regenerates the original 10,000 paired test channels with seed 2488. Depth 0 evaluates the equal-power initial covariance. Depths 1 through 16 load the corresponding weights. The script reproduces the 17 DeepMM mean secrecy rates and writes a CSV and PNG under `results/`.

### Table 1

```bash
python scripts/benchmark_table1.py --samples 10
python scripts/benchmark_table1.py
```

The full run evaluates 10,000 channels per configuration with the original seeds, one PyTorch CPU thread, and one untimed warmup per configuration. Each timed call executes six unfolded layers for one channel. The output CSV reports newly measured process CPU and wall times. New times depend on the CPU and software environment. Both scripts cover the DeepMM results. The comparator curves and timing columns require separate baseline implementations and artifacts.

## License

This project is released under the [MIT License](LICENSE).
