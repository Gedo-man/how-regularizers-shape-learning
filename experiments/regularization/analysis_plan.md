# Anatomy of Learning in Convolutional Neural Networks

## Frozen exploratory analysis plan

- Plan version: `1.1`
- Frozen: `2026-07-31`
- Dataset: CIFAR-10
- Status: exploratory five-seed study

This study asks how regularization changes the learning process inside a fixed
convolutional network. Final accuracy is an outcome, not the intellectual
center. The primary objects of study are example-level learning and forgetting,
decision margins, confidence calibration, parameter norms, and representation
geometry.

The language in the analysis must remain mechanistic. A network may learn a
linearly accessible representation or repeatedly forget an example; these
measurements do not establish human-like thought, memory, or concepts.

## Data and leakage policy

The original 50,000-image CIFAR-10 training set is split once into 45,000
training and 5,000 validation images. The split is stratified, with 4,500 train
and 500 validation images per class, and is generated from fixed split seed
`20260731`. Original CIFAR-10 indices are retained as stable example IDs.

- Training images fit network parameters and probes.
- Validation images are used for development and all checkpoint-level
  comparisons.
- The 10,000-image official test set is evaluated once per completed run at
  epoch 30.
- No hyperparameter or hypothesis may be changed in response to test results.
- A later confirmatory study must use a new written plan if any recipe changes.

## Fixed model and training recipe

All conditions use the existing CIFAR-scale `AblationResNet`, BatchNorm,
standard random-crop and horizontal-flip augmentation, SGD with momentum 0.9,
initial learning rate 0.1, cosine decay, batch size 128, and 30 epochs.

The four primary conditions differ from baseline in exactly one setting:

| Condition | Changed setting |
| --- | --- |
| baseline | none |
| weight_decay | optimizer weight decay = 0.0005 |
| label_smoothing | cross-entropy label smoothing = 0.1 |
| dropout | residual-block spatial dropout = 0.2 |

BatchNorm versus GroupNorm is not part of this comparison. It will require a
separate normalization-by-batch-size factorial study at batch sizes 16, 32,
and 128.

## Seeds and checkpoints

The exploratory study uses paired seeds `0, 1, 2, 3, 4`: treatment seed `s` is
compared only with baseline seed `s`. Ten or more paired seeds are required
before presenting the estimates as confirmatory evidence.

Model checkpoints are retained at epochs `0, 1, 5, 10, 20, 30`. To control
storage, the exploratory implementation may retain full checkpoint weights only
for seed 0, while every seed records online scalar and example-level summaries.

## Pre-registered hypotheses

- **H1, weight decay:** weight decay reduces the parameter L2 norm and increases
  the representation separation ratio
  `trace(S_between) / trace(S_within)`.
- **H2, label smoothing:** label smoothing reduces expected calibration error
  and negative log-likelihood, even if accuracy changes little.
- **H3, dropout:** dropout increases training difficulty, delays first learning,
  and may increase example-level forgetting events.
- **H4, hierarchy:** animal-versus-vehicle labels become linearly accessible
  earlier than the ten fine CIFAR-10 classes.
- **H5, forgotten examples:** frequently forgotten examples have smaller final
  true-class margins and larger distances from their class centroids.

The directional language above is fixed. Null or opposite results are reported
as such.

## Measurements

Every epoch records optimization loss/accuracy, clean-train loss/accuracy,
validation loss/accuracy, learning rate, parameter L2 norm, final-minibatch
gradient L2 norm, pooled-activation mean/variance, mean true-class margin,
confidence, NLL, Brier score, and ECE.

For each clean training example and epoch, the compact event log records stable
ID, correctness, predicted class, confidence, and true-class logit margin.
Derived quantities are:

- first-learning epoch: first epoch at which prediction is correct;
- forgetting count: number of correct-to-incorrect transitions;
- never learned: no correct epoch in the observed trajectory;
- final confidence and margin;
- class-conditional summaries.

Validation and final test probability snapshots are retained. Full activations
for every image at every epoch are not retained.

## Representation analyses

At selected checkpoints, layer outputs are summarized for the stem, residual
stages 1-3, and pooled representation.

- Linear probes measure animal-versus-vehicle and ten-class accessibility.
- Geometry measures class centroids, within-class scatter, between-class
  scatter, their trace ratio, centroid cosine similarity, nearest-centroid
  accuracy, and k-nearest-neighbor accuracy.
- Decision analysis measures the true-class margin
  `z_y - max(z_k for k != y)`.
- Calibration analysis reports NLL, multiclass Brier score, reliability bins,
  and ECE with 15 equal-width bins.
- Robustness analysis uses three fixed corruptions in raw `[0, 1]` pixel space:
  additive Gaussian noise with standard deviation `0.10`, Gaussian blur with a
  `5 x 5` kernel and standard deviation `1.0`, and a brightness increase of
  `0.15` followed by clipping. Clean and corrupted accuracy are both reported.

UMAP or t-SNE plots, if added, are visualization only and cannot substitute for
the quantitative geometry measurements.

## Statistical analysis

Condition effects are paired by seed. For each scalar endpoint, report the
paired mean difference, standard deviation of paired differences, 95% paired
t interval, raw paired t-test p-value, and Holm-adjusted p-value within a
declared metric family. Effect sizes and intervals are primary; p-values are
secondary.

With five pairs, estimates are explicitly exploratory and low-powered. The
report must not convert non-significance into evidence of no effect.

For example-level associations, examples are not treated as independent
replicates of the training condition. Associations are summarized within run
first and then compared across paired seeds.

## Primary exploratory endpoints

The first public v2 report will prioritize:

1. parameter norm and validation separation ratio for H1;
2. validation ECE and NLL for H2;
3. median first-learning epoch and mean forgetting count for H3;
4. coarse and fine probe accuracy by layer/checkpoint for H4;
5. within-run association of forgetting with margin and centroid distance for
   H5.

Accuracy, Brier score, nearest-centroid accuracy, kNN accuracy, corruption
accuracy, and per-class analyses are supporting endpoints.

## Reproducibility and stopping

Each run stores the full resolved config, split fingerprint, package versions,
hardware, seed, metric-definition version, and completion marker. A partial run
is never silently treated as complete. The intended stopping point is exactly
30 epochs for all four conditions and five paired seeds; early stopping is not
used.
