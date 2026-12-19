# Understanding Transformer Architectures

Open [Explore.ipynb](Explore.ipynb) to inspect the saved results and run the examples. For a quick comparison, see the [overview figure](runs/figures/01_overview.png). [FINDINGS.md](FINDINGS.md) explains the results, [PROTOCOL.md](PROTOCOL.md) describes the design and theoretical bounds, and [SOURCES.md](SOURCES.md) lists the papers, software and AI assistance. This package contains the experimental work. The course report is separate.

The experiments use the same synthetic records for three retrieval tasks. Each of 13 configurations was trained with five paired seeds, yielding 195 final checkpoints. Each checkpoint was tested at three sequence lengths. Fixed seeds reproduce the data without downloads. Each run took 800 optimizer steps and processed 51,200 sequences with 358,400 supervised positions. The 195 runs account for 156,000 optimizer steps. These totals exclude the pilot.

## Reproducing the experiments

Extract the archive to a writable directory and open a terminal in the folder containing `train.py`. A fresh Python 3.10 environment is recommended. The original runs used Windows x64, Python 3.10.9 and PyTorch 2.0.1+cpu. The dependency versions are pinned for reproducibility. Other versions may give slightly different numerical results.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_lab
python verify.py --hashes
```

The last command checks the original file hashes, loads all project checkpoints and independently computes the length-8 labels. It compares the number of correct tokens and the sequence exact-match rate against the recorded results. Run it before editing files or saving the notebook. For subsequent checks of the model outputs alone, omit `--hashes`.

To explore the results interactively, install JupyterLab and select a kernel that uses the same Python environment.

```bash
python -m pip install jupyterlab
python -m jupyter lab Explore.ipynb
```

To reproduce one model in a separate folder, run the following command.

```bash
python train.py --task switch --variant base --seed 11 --out single
```

For a full reproduction, use the same `--out` path throughout. The commands below preserve the supplied `runs` folder. If training stops early, repeat the training command with `--resume` using the same code and output directory to skip completed checkpoints. A single run produces one model and its log. The batch analysis requires the full experiment matrix.

```bash
python train.py --workers 4 --out rerun
python evaluate.py --workers 4 --out rerun
python probe.py --out rerun
python summarize.py --out rerun
python figures.py --out rerun
python verify.py --out rerun
```

Each process uses one PyTorch CPU thread. Set `--workers 1` if memory is limited. The original main batch used seven workers, the follow-up used three and evaluation used five. No GPU is required. Wall-clock times are for reference only. To redraw the supplied figures, run `python figures.py`. The default output directory is `runs`.

## File guide

| File or folder | Contents |
|---|---|
| `data.py`, `model.py` | Data generation, target values, source indices, query/key/value projections, self-attention and architectural switches |
| `train.py` | Paired training under a fixed step budget, validation and checkpoint saving |
| `evaluate.py`, `probe.py` | Evaluation at three lengths, switch flips, individual head ablations and head selection on validation data |
| `summarize.py`, `figures.py` | Completeness checks, paired differences, summary statistics and six figures in PNG and SVG |
| `test_lab.py`, `verify.py` | Seven unit tests and an independent recount using all checkpoints |
| `runs/weights/`, `runs/logs/` | Model state dictionaries and training logs named by task, variant and seed |
| `runs/summary.csv`, `runs/paired.csv` | Means and sample standard deviations for 117 groups, plus 585 per-seed observations with paired differences |
| `runs/scores.csv`, `runs/positions.csv` | Per-model scores and accuracy by position. The cos1 and cos2 columns measure mean cosine similarity between different rows of the same sequence after each layer. |
| `runs/curves.csv` | All 7,995 log entries. Each interval records mean training cross-entropy and maximum pre-clipping gradient norm over 20 steps. These fields are empty at step zero. |
| `runs/residuals.csv` | Four combinations of residual paths. The interaction in percentage points equals the score with both removed minus both single-removal scores plus the baseline, multiplied by 100. |
| `runs/switch.csv`, `runs/switch_summary.csv` | Branch accuracy on conflicting targets. The wrong_rule column counts predictions matching the alternative rule, change measures prediction changes after flipping all switches, and both measures correctness under both settings. All three are proportions. |
| `runs/heads.csv`, `runs/max_drop.csv` | Individual head interventions. The mass column measures attention on the correct source and top1 measures how often that source gets the most attention. Maximum drops are descriptive, selected after testing. |
| `runs/probe.csv` | Heads ranked on validation data and muted on test data. The k column counts muted heads. The uniform_acc column averages over all subsets of size k. |
| `runs/bias.csv`, `runs/examples.csv` | Scaled relative biases and selected seed-11 examples, including sequence zero and up to two of the earliest sequences containing errors per selected condition |
| `SHA256SUMS.txt` | Checksums for the original package contents |

The task names are `previous`, `lookup` and `switch`. Match configuration names and parameter counts in `summary.csv` to the implementation in `model.py`. The columns `acc`, `sd`, `exact` and `early_auc` use proportions. Fields ending in `pp` use percentage points. Standard deviations are sample standard deviations across seeds. Learning-speed metrics come from length-8 validation and appear in all three test rows for each checkpoint. Count these rows as one training run. Position indices start at zero. Layer and head indices in diagnostic tables start at one.

## Experiment history and checks

The main batch comprised 165 runs across 11 configurations. Variation in validation accuracy across seeds for `no_skip` motivated 30 follow-up runs with `no_attn_skip` and `no_ffn_skip`. These complete a 2 × 2 comparison using the original runs with both or neither residual path present. The head-subset intervention was an exploratory follow-up to the initial results. Training configurations stayed fixed. Head ranking used a separate validation set. The follow-up analysis has no additional independent confirmation set.

Checks included unit tests, experiment-matrix validation, an independent label calculation, notebook execution and visual inspection of the figures. A separate rerun of `switch / base / 11` reproduced all 33 state tensors element for element. Wall-clock times will vary. Before submission, review the implementation and retain the source and AI assistance disclosures required by the course.
