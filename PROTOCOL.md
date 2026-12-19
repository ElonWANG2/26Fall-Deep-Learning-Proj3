# Experimental protocol and scope

When a model reads the same records to retrieve the previous value, look up a key or switch between these rules, which components determine what it can represent? Which affect learning speed under a fixed budget or generalization to longer sequences? This independent synthetic study uses retrieval accuracy. Reproducing published machine translation scores is outside its scope.

## Pilot and hypotheses

The evaluation plan was fixed before formal testing. A Switch pilot used a separately generated training set with seed 9001 and initialization seed 101. The baseline reached high validation accuracy early. This motivated recording learning speed alongside in-distribution accuracy and using a fixed budget of 800 steps. Test scores played no role in tuning or checkpoint selection. The following hypotheses were design expectations and were not formally preregistered.

1. Removing position information should limit Previous and Switch while leaving Lookup solvable. If results exceed the symmetry bound by more than sampling variation can explain, check for unintended order information.
2. Parallel heads might help Switch. Compare training with different head counts and temporarily muting heads in a trained model as separate experiments.
3. Removing residual connections or normalization may slow optimization. Copying a value might require little computation from the feed-forward network, while switching rules could benefit from additional nonlinearity.
4. The offset to the preceding row is independent of absolute coordinates. Relative bias should therefore help on longer sequences. Compare scale factors of 1 and 5 to assess how much the optimization scale affects this comparison.

## Data and evaluation

Each sequence contains L records of the form (k, v, q, s). Keys k and values v are sampled independently without replacement from 0 through 15. Queries q are a random permutation of the keys. Each switch s is an independent fair bit. The three tasks use identical inputs and separately trained models.

The bidirectional encoder sees the entire input with no causal mask. Positions are zero-indexed. Only positions i = 1, …, L − 1 contribute to training loss and evaluation. For Switch, s = 0 selects the preceding row's value and s = 1 selects the value at the unique row j whose key equals the query at i. Previous always applies the first rule and Lookup always applies the second. Neither target values as labels nor source indices are passed to the model. A query may point to its own row. Both rules may return the same value.

| Split | Length | Sequences | Data seed |
|---|---:|---:|---:|
| Training | 8 | 51,200 | 1001 |
| Validation | 8 | 512 | 2001 |
| Test | 8 | 2,048 | 3001 |
| Longer test | 12 | 2,048 | 3002 |
| Longer test | 16 | 2,048 | 3003 |

Each training example is used once. The five paired seeds (11, 23, 37, 53, 71) vary initialization and training order while holding the datasets fixed. See `data.py` for split generation.

- **Primary metric.** Token accuracy at the final checkpoint is the fraction of scored positions with the correct predicted value. Sequence exact match requires every scored position in a sequence to be correct. Cross-entropy uses natural logarithms.
- **Learning speed.** Validation accuracy is recorded every 20 steps, including step zero. We report the first recorded step at or above 95% accuracy and the trapezoidal area under the validation accuracy curve from steps 0 to 200 divided by 200. Runs that never reach the threshold have a blank crossing time. The median crossing time covers successful runs only and is accompanied by their count.
- **Variation.** Report the mean and sample standard deviation over five runs. Compute differences within each seed before aggregating. This variation reflects initialization and training order. It does not estimate uncertainty across datasets. All models share the same test examples, and positions within a sequence are dependent.

## Architecture and training controls

The baseline has two blocks, model width 48, four attention heads, feed-forward width 96, GELU, pre-layer normalization and a final LayerNorm. AdamW uses a learning rate of 0.003 and weight decay of 0.01. Gradient norms are clipped to 1. Training uses batches of 64 without dropout or warm-up. All variants receive the same number of updates and examples. Computational cost varies across variants, and parallel training times are recorded for reference only.

| Variant | Change from the baseline |
|---|---|
| `h1`, `h2`, `base`, `h8` | Use 1, 2, 4 or 8 heads of width 48, 24, 12 or 6, respectively. Projection shapes stay fixed. |
| `no_skip` | Remove the additive residual paths around both attention and feed-forward sublayers. |
| `no_attn_skip`, `no_ffn_skip` | Remove only the named residual path in each block. These two follow-up variants complete the residual comparison. |
| `no_norm` | Remove every LayerNorm, including the final one. |
| `no_mlp` | Remove the full feed-forward branch and its normalization. |
| `linear_mlp` | Replace GELU with the identity and retain both affine maps, the branch's pre-normalization and the same parameter count. Two affine maps can be combined, so equal parameter counts do not imply equal expressive power. |

The baseline adds learned absolute position vectors for length 8. At greater lengths it linearly interpolates the table in one dimension with endpoints aligned. Periodic repetition of the original table provides an additional sensitivity check. The `no_pos` variant removes position information entirely.

The `relative` and `relative1` variants replace absolute positions with a scalar term added to each attention score. Each layer and head has a separate table. For query i and key j, the added term is α times the learned entry for j − i clipped to [−7, 7]. The scale α is 5 for `relative` and 1 for `relative1`. All entries start at zero. Both directions are learnable, with no preferred offset built in. Longer sequences also change the candidate count, probability of a self-lookup and coverage of the key and value vocabularies.

## Failure diagnostics

On Switch, examine the two branches separately at positions where the rules disagree. Flip all switch bits in a sequence at once and check whether each position is correct before and after the change. For individual head interventions, zero the selected head's output before concatenation without retraining. Attention alignment and performance after intervention measure different properties. Head indices need not correspond across seeds.

A follow-up ranks first-layer heads separately for each model, seed and branch by mean attention on the correct source at conflicting validation positions. The test intervention mutes the top k heads. The comparison averages over every subset of k heads in the same layer.

## A testable symmetry bound

Guessing uniformly among 16 labels gives 6.25% accuracy. Without position information or a mask, the shared self-attention encoder is permutation equivariant. Given the current row and the unordered set of all other rows, each of the remaining L − 1 rows is equally likely to be the predecessor. Every value is distinct. This yields the following upper bounds on population token accuracy.

| Task | Upper bound | At length 8 |
|---|---|---:|
| Previous | 1 / (L − 1) | 14.29% |
| Lookup | 1 | 100% |
| Switch | (1 + 1 / (L − 1)) / 2 | 57.14% |

A finite test sample may slightly exceed the population bound. These bounds apply to the full distribution. Conditioning on positions where the two rules disagree changes the distribution.
