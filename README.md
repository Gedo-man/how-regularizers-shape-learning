# How Regularizers Shape Learning

**Live website:** https://gedo-man.github.io/how-regularizers-shape-learning/

An ablation study: the same small CNN is trained on CIFAR-10 with weight decay, label smoothing, dropout, or none of them. It compares accuracy, calibration, forgetting and how the classes separate inside the network.

## Results

30 epochs, five seeds per setting, trained from scratch. Means over the seeds:

| Setting | Test accuracy | Validation ECE | Forgetting events per example |
| --- | --- | --- | --- |
| Baseline | 89.28% | 0.043 | 1.27 |
| Weight decay (5e-4) | 90.65% | 0.024 | 2.07 |
| Label smoothing (0.1) | 89.78% | 0.071 | 1.13 |
| Dropout (0.2) | 87.79% | 0.026 | 1.15 |

ECE is calibration error, lower is better. A forgetting event is a training example going from correct to incorrect.

The hypotheses were written before these runs, but after the results of the earlier three-seed study were known:

| Hypothesis | Outcome |
| --- | --- |
| H1. Weight decay lowers the parameter norm and separates classes more | Both happened |
| H2. Label smoothing lowers ECE and NLL | Wrong: both got worse on validation data |
| H3. Dropout delays first learning and may add forgetting | No delay detected; forgetting went down, not up |
| H4. Animal/vehicle labels are readable before the ten classes | Not settled: animal/vehicle probes score higher at every checkpoint, but also before training, and it is an easier task. One seed only |
| H5. Often-forgotten examples have smaller margins and sit further from their class centre | Clear for margins (rank correlation about -0.6 to -0.67), weak for distance (0.08 to 0.30) |

An earlier study with three seeds also tested GroupNorm; see `report/ablation.html`.

## Limits

- Five seeds is exploratory. A confirming study needs at least ten.
- One architecture, one dataset, 30 epochs.
- In the five-seed study the test set was used once per run, at the end. The earlier three-seed study logged test accuracy every epoch.
- The ResNet-50 pages show a pretrained network. They are not part of the study.
- The ResNet-50 files keep 8 evenly spaced channels per layer, to keep the repository small.

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q

.venv/bin/python src/train_dynamics.py \
  --config configs/baseline.yaml \
  --seed 0 \
  --epochs 30 \
  --results-dir results/learning_dynamics_v1 \
  --save-checkpoints \
  --evaluate-test
```

To see the pages:

```bash
python -m http.server 8000 --directory report
```

## Files

| Path | What it is |
| --- | --- |
| `src/model.py` | The CNN |
| `src/train_dynamics.py` | Training and logging for the five-seed study |
| `scripts/run_full_study.sh` | Runs everything: training, statistics, probes, pages |
| `scripts/run_learning_study.py` | Trains all settings and seeds |
| `scripts/analyze_learning_study.py` | Statistics |
| `experiments/regularization/analysis_plan.md` | The plan, written before the five-seed runs |
| `configs/` | One file per setting |
| `report/` | The result pages and their data |
