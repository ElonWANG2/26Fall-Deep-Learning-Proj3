# Experimental findings

The three tasks use identical input records. **Previous** copies the preceding row's value. **Lookup** retrieves the value whose key matches the current query. **Switch** uses a bit in each row to choose between the two rules. All models are two-layer bidirectional encoders trained on sequences of length 8. Unless specified otherwise, percentages are mean test token accuracies across five paired seeds. Values after ± are sample standard deviations.

## 1. Which components matter at the training length?

| Configuration | Parameters | Previous (%) | Lookup (%) | Switch (%) |
|---|---:|---:|---:|---:|
| Four-head baseline | 39,840 | 100.00 | 100.00 | 99.99 ± 0.01 |
| No position information | 39,456 | 14.38 | 100.00 | 57.30 ± 0.14 |
| Relative bias ×5 | 39,576 | 100.00 | 100.00 | 100.00 ± 0.00 |
| One head | 39,840 | 100.00 | 100.00 | 99.89 ± 0.07 |
| Attention residual removed | 39,840 | 99.98 | 50.29 | 58.50 ± 23.74 |
| Feed-forward residual removed | 39,840 | 100.00 | 99.92 | 99.93 ± 0.12 |
| Both residual paths removed | 39,840 | 94.23 | 58.54 | 63.92 ± 32.94 |
| No LayerNorm | 39,360 | 100.00 | 100.00 | 99.95 ± 0.07 |
| No feed-forward branch | 20,928 | 100.00 | 100.00 | 99.94 ± 0.10 |
| Feed-forward branch without GELU | 39,840 | 100.00 | 100.00 | 99.98 ± 0.02 |

Rounding can produce a displayed score of 100.00 even when some predictions are wrong. [Per-seed results](runs/paired.csv) cover all 13 configurations.

### The need for position information depends on the rule

Without positions, accuracy approached 1/7 on Previous and 4/7 on Switch. Lookup remained fully solvable. The current row and the unordered collection of other rows provide no clue about which row immediately preceded the current one. The model can still use the set of available values. Comparing it only with uniform guessing over 16 labels would overstate its use of order. See the [symmetry argument](PROTOCOL.md).

### The two residual paths have different effects

After removal of the attention residual, only one of five Switch runs reached 95% validation accuracy. When only the feed-forward residual was removed, all five reached the threshold, but the median crossing time increased from 220 to 380 steps.

On Lookup, the mean cosine similarity between different rows after the second layer increased from −0.057 in the baseline to 0.364 without the attention residual. This is consistent with row representations becoming more alike. Some seeds still succeeded, so the failures do not establish that the architecture cannot represent the rule. In some tasks, deleting both paths gave a higher mean score than deleting only the attention residual. The sign of the paired interaction varied across seeds. See [residual comparisons](runs/residuals.csv).

### One head was sufficient, and separate runs succeeded without LayerNorm or the feed-forward branch

| Heads | Mean Switch validation accuracy over steps 0–200 | Median first step at 95% |
|---:|---:|---:|
| 1 | 52.15% | 260 |
| 2 | 49.91% | 220 |
| 4 | 46.56% | 220 |
| 8 | 41.45% | 280 |

An early lead did not guarantee an earlier threshold crossing. Removing LayerNorm yielded 53.70% mean early accuracy on Switch, providing little support for a general optimization penalty in this setting. Removing the entire feed-forward branch reduced the parameter count by about 47.5% while retaining 99.94% final Switch accuracy. These tasks primarily require retrieving existing values. They provide limited evidence about deeper networks, language modeling or complex arithmetic.

## 2. Where did the models fail when sequence length doubled?

| Configuration at length 16 | Previous | Lookup | Switch | Switch exact match |
|---|---:|---:|---:|---:|
| Interpolated absolute positions | 18.87% | 100.00% | 58.93% | 0.01% |
| No position information | 6.69% | 100.00% | 53.23% | 0.00% |
| Relative bias ×1 | 92.95% | 100.00% | 97.74% | 71.93% |
| Relative bias ×5 | 99.48% | 100.00% | 99.95% | 99.18% |

**Relative offsets transferred to longer sequences.** Baseline Switch accuracy fell from 99.99% at length 8 to 73.98% at length 12 and 58.93% at length 16. At length 16, the paired gain from relative bias ×5 was 41.02 ± 1.22 percentage points. The gap in sequence exact match was larger because all 15 scored positions had to be correct simultaneously.

Repeating the absolute position table periodically raised length-16 Switch accuracy to 71.55%. Both relative variants scored higher. The difference between ×1 and ×5 indicates that the optimization scale also mattered. Interpolation alters the spacing of adjacent coordinates, while repetition assigns the same coordinates to multiple positions. These are the only two absolute-table extension methods tested.

**Most errors involved the preceding row.** At length 16, restricting attention to positions where the two rules disagreed, the baseline achieved 99.74% on the Lookup branch and 16.94% on the Previous branch. For positions originally using Previous, flipping every switch changed 90.83% of predictions. Only 16.71% were correct under both settings. Relative bias ×5 achieved 99.88% on the same paired correctness measure. A model can respond to the switch and still retrieve the wrong row.

**A reproducible failure.** In [examples.csv](runs/examples.csv), select Switch, seed 11, length 16 and example 0. At position 3 the switch is zero, so the target is the value 12 from position 2. The baseline predicts 5 and the relative model predicts 12. In the same sequence, position 6 has switch 1. Its query key 9 appears at position 15, and both models correctly return 14. Section 3 of the [notebook](Explore.ipynb) recomputes these predictions.

## 3. How does training one head compare with muting a trained head?

For each model, seed and branch, we ranked the four first-layer heads by their mean attention on the correct source at conflicting positions in the length-8 Switch validation set. We then muted the top k heads during testing while keeping all weights frozen. The uniform control averages over every subset of the same size.

| Baseline branch | No heads muted | Highest-ranked head muted | One head muted uniformly | Top three heads muted |
|---|---:|---:|---:|---:|
| Lookup | 99.99% | 11.31% | 77.82% | 11.41% |
| Previous | 99.99% | 96.11% | 98.72% | 7.63% |

The trained baseline relied heavily on one head for Lookup. Previous tolerated the loss of a single head. The strong results from training one head from scratch show that training can find other solutions. Muting heads also changes the scale of the output. The resulting accuracy loss cannot quantify how much knowledge a single head contains. This exploratory analysis involved no retraining.

## 4. Reading the figures and interpreting the results

- [Overview](runs/figures/01_overview.png) compares early learning, testing at the training length and testing at twice that length. In the [length comparison](runs/figures/02_length.png), shading around solid lines shows one sample standard deviation across five seeds, clipped to the displayed range. The dashed repetition curve shows the mean. The Lookup curves nearly overlap.
- The top row of the [learning curves](runs/figures/03_learning.png) shows the first 320 steps with shaded sample standard deviations. The bottom row covers all 800 steps. Thin red lines trace individual runs without the attention residual. In the [residual comparison](runs/figures/04_residuals.png), gray lines join paired seeds, dark horizontal bars show means and the horizontal axis names the paths retained.
- In the [head interventions](runs/figures/05_interventions.png), solid lines follow the validation ranking and dashed lines show the uniform control. In the [switch-flip results](runs/figures/06_switch.png), the accuracy under both settings gives the two original branches equal weight. Some lines overlap. The CSV files contain the underlying values.

Five seeds characterize variation in initialization and training order. A common hyperparameter setting makes comparisons easier but may favor certain variants. Increasing length expands both the candidate set and vocabulary coverage. The models trained only at length 8 and were tested up to length 16. The symmetry bound assumes unmasked bidirectional attention, distinct values and randomized row order. The conclusions apply to these controlled tasks and do not establish which components large causal language models require.
