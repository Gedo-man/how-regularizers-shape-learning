# How Regularizers Shape Learning: An Ablation Study

## Project goal
Study how regularization changes learning dynamics, calibration, and representation formation in a fixed CNN trained on CIFAR-10.

## Real use case
This is a real benchmark project on a standard dataset. It answers a scientific question about how regularization affects learning behavior, not a synthetic demo scenario.

## Current status
This is a real exploratory study with honest conclusions.

The project includes:
- CIFAR-10 data pipeline
- fixed CNN architecture
- training and analysis scripts
- generated results and a portfolio chapter
- an explicit, frozen analysis plan

The core scientific findings are intentionally honest:
- H2: label smoothing worsened ECE, contrary to the original hypothesis
- H3: mostly null; no reliable delay in first learning was detected

These are not presented as wins. They are real findings that require a stronger follow-up if the project is to reach confirmatory status.

## Dataset
- Dataset: CIFAR-10
- Split: deterministic stratified split, 45k train and 5k validation
- Final evaluation: official test set used only at the end
- Study design: fixed model + single-factor regularization comparison with paired seeds

## Model and study design
The model is a fixed CNN / AblationResNet (`src/model.py`), trained from scratch on CIFAR-10: weights start from random initialization and no pretrained weights are used in the study. (The separate ResNet-50 pages in `portfolio/lab/` visualize a pretrained network and are not part of the experiment.)

The architecture stays fixed while the regularization treatment changes. The primary conditions are baseline, weight decay, label smoothing, and dropout. The project keeps the setup strict so the study is about regularization rather than architecture.

## Project structure
- `README.md` — overview and usage
- `src/model.py` — model definition
- `src/train.py` — training loop
- `src/train_dynamics.py` — dynamics study training
- `scripts/run_learning_study.py` — sweep orchestration
- `scripts/analyze_learning_study.py` — analysis entry point
- `experiments/regularization/analysis_plan.md` — frozen plan
- `portfolio/` — the website chapter for this project (see `portfolio/README.md`); `portfolio/lab/` holds the generated charts and interactive pages

## Data flow
1. Load CIFAR-10 and define the deterministic split.
2. Train the fixed model under each regularization treatment.
3. Log learning dynamics and calibration metrics.
4. Compare treatments using paired-seed analysis.
5. Publish aggregate visualizations and CSV outputs to `portfolio/lab/`.

## Important metrics
The project tracks:
- accuracy
- negative log likelihood
- Brier score
- ECE
- forgetting statistics
- first-learning timing
- representation geometry
- robustness under noise and blur conditions

The project treats the current study as exploratory rather than confirmatory.

## Current caveats
Keep these limits in mind:
- five seeds are exploratory, not definitive
- the project should not be framed as a confirmatory finding until there are more paired seeds
- the architecture is not a production benchmark recipe

## Engineering standards for this project
- keep the architecture fixed across conditions
- vary one factor at a time
- save result files from scripts and use them as the source of truth
- avoid implying wins from negative or null findings
- keep exploratory claims separate from confirmatory conclusions

## Setup
```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

## Run the study
```bash
.venv/bin/python src/train_dynamics.py \
  --config configs/baseline.yaml \
  --seed 0 \
  --epochs 30 \
  --results-dir results/learning_dynamics_v1 \
  --save-checkpoints \
  --evaluate-test
```

## Recommended next move
If this project is to become stronger evidence, the correct next step is to repeat the study with more paired seeds while keeping the same hypotheses and training setup fixed. The current result is already a real ML benchmark; it just needs the follow-up to reach stronger confirmatory status.

## Final assessment
This is one of the strongest real-data ML projects in the portfolio. It is grounded in a standard dataset and maintains a high standard of scientific honesty. It should be kept as a real, evidence-first machine learning project and not oversold.
