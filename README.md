---
title: ML Ablation Laboratory
emoji: "\U0001F4C8"
colorFrom: yellow
colorTo: green
sdk: static
app_file: report/index.html
pinned: false
---

# Anatomy of Learning in Convolutional Neural Networks

The project began as a CIFAR-10 accuracy ablation. The completed v1 benchmark
is preserved, but the main research question is now:

> How does regularization change example-level learning, representation
> formation, confidence, forgetting, and generalization inside a fixed CNN?

The public website remains deliberately simple:

```text
training -> compact run artifacts -> aggregate CSV -> report/
```

There is no web server, database, React application, or notebook runtime.
The static report is ordinary HTML, PNG, GIF, and CSV.

`report/model-3d.html` is a dependency-free interactive Canvas explorer of the
complete `AblationResNet`: orbit/zoom controls, selectable residual stages,
exact tensor shapes and parameter counts, variant explanations, and animated
forward and backward signal paths.

`report/resnet50-microscope.html` inspects real frozen ImageNet ResNet-50 V2
activations for five openly licensed images. Regenerate its on-demand uint8
activation files with `scripts/export_resnet50_activations.py`; exact logits,
probabilities, source attribution, and stem weights are retained in the
manifest.

`report/resnet50-3d.html` is the companion interactive journey: a rotatable
full-model scene with the stem, all 16 residual bottlenecks, real activation
textures, expandable internal operations, camera-following signal travel, and
the final ImageNet prediction funnel.

## V2 study design

The frozen plan is
[`experiments/regularization/analysis_plan.md`](experiments/regularization/analysis_plan.md).
It specifies:

1. a deterministic stratified 45,000 train / 5,000 validation split;
2. baseline, weight decay, label smoothing, and dropout conditions;
3. five matched seeds and 30 epochs;
4. stable per-example IDs, first-learning epochs, and forgetting events;
5. margins, NLL, Brier score, ECE, parameter norms, and representation scatter;
6. selected checkpoints at epochs 0, 1, 5, 10, 20, and 30;
7. coarse animal-versus-vehicle and fine ten-class linear probes;
8. fixed Gaussian-noise, blur, and brightness corruptions.

GroupNorm is intentionally excluded. BatchNorm versus GroupNorm requires a
separate normalization-by-batch-size factorial.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

## Run the learning-dynamics study

One run writes a readable `epoch_log.csv`, compact aligned example arrays,
final validation/test logits, representation summaries, corruption accuracy,
provenance, and an explicit completion marker:

```bash
.venv/bin/python src/train_dynamics.py \
  --config configs/baseline.yaml \
  --seed 0 \
  --epochs 30 \
  --results-dir results/learning_dynamics_v1 \
  --save-checkpoints \
  --evaluate-test
```

The complete four-condition sweep is:

```bash
.venv/bin/python scripts/run_learning_study.py \
  --seeds 0 1 2 3 4 \
  --epochs 30 \
  --evaluate-test
```

The test loader is created only after epoch 30. A nonempty partial run is never
silently deleted or treated as complete.

## Analyze and publish v2

```bash
.venv/bin/python scripts/analyze_learning_study.py --require-complete
.venv/bin/python scripts/analyze_representations.py
.venv/bin/python scripts/build_learning_site.py
.venv/bin/python scripts/publish_hf.py
```

The public site receives aggregate CSV files and generated visuals. Local
checkpoints and full per-example arrays are not published.

The post-freeze
[`probe_convergence_audit.md`](experiments/regularization/probe_convergence_audit.md)
documents a numerical correction to 33 seed-0 ten-class probes that originally
reached the optimizer limit. All reported probes now converge; this does not
remove the larger limitation that checkpoint probes use only one seed.

The executed notebook
[`notebooks/04_one_step_math.ipynb`](notebooks/04_one_step_math.ipynb) opens one
real CIFAR-10 update: logits, softmax, cross-entropy, `dL/dz = p-y`, a numerical
parameter-gradient check, and an embedded animation of actual final-layer
updates.

The website also embeds a Manim explanation of that six-stage loop. Re-render it
from the reproducible source after installing `requirements-manim.txt` and the
native Cairo, Pango, FFmpeg, and LaTeX tools required by Manim:

```bash
.venv/bin/python -m manim -qm --disable_caching \
  --media_dir /tmp/ml-ablation-manim \
  src/training_loop_manim.py DeepLearningTrainingLoop
```

## Preserved v1 benchmark

The original study is 5 conditions x 3 seeds x 30 epochs: 15 training
runs and 450 logged epochs.

```bash
.venv/bin/python src/run_ablation.py \
  --seeds 0 1 2 \
  --epochs 30 \
  --data-dir data \
  --results-dir results/full \
  --skip-existing
```

`--skip-existing` skips a run only when all 30 epoch rows are present.
If a run was interrupted, rerunning the command replaces that partial
config/seed run and starts it cleanly.

The authoritative output is:

```text
results/full/training_log.csv
```

Each row records the condition, seed, epoch, learning rate, optimization
metrics, clean train metrics, test metrics, generalization gap, elapsed
time, and metric definition. The changed hyperparameters stay in the
small YAML config files where they belong. You can open the log directly
in a spreadsheet.

Analyze and rebuild the preserved v1 page with:

```bash
.venv/bin/python src/analyze.py --results-dir results/full
.venv/bin/python scripts/build_site.py \
  --results-dir results/full \
  --site-dir report
```

Open the local report:

```bash
.venv/bin/python -m http.server 8000 --directory report
```

Then visit `http://localhost:8000`.

## Publish with GitHub Pages

The repository includes `.github/workflows/pages.yml`. It publishes only
the generated `report/` directory.

1. Create a public GitHub repository and push this project to `main`.
2. In GitHub, open **Settings -> Pages**.
3. Set **Source** to **GitHub Actions**.
4. Run **Publish experiment report** or push a change under `report/`.

The training sweep is intentionally not run on a standard GitHub-hosted
runner. CIFAR-10 training belongs on a GPU machine. GitHub Actions only
publishes the already generated static report.

## Publish as a Hugging Face Static Space

Create a public Space with **Static HTML** as the SDK, then upload the
complete selected project with:

```bash
.venv/bin/python scripts/publish_hf.py
```

The same static files can therefore be hosted on both GitHub Pages and
Hugging Face without maintaining two web applications. The publish
script uses `HF_TOKEN` when set; otherwise it asks Git's existing
credential helper for the Hugging Face token. It never writes a token
into the repository.

## Experimental discipline

- The v2 hypotheses and data policy were committed before v2 test evaluation.
- The model architecture and training recipe are fixed across conditions.
- Every treatment changes exactly one regularization setting.
- Examples are not misrepresented as independent treatment replicates.
- Treatment effects use matched-seed differences, paired intervals, paired
  tests, and Holm correction within declared metric families.
- Five seeds are exploratory. Ten or more paired seeds are needed for stronger
  confirmatory claims.
- "Forgetting" and "linear accessibility" are operational measurements, not
  evidence that the CNN thinks or remembers like a person.

Do not claim that the numerically best condition is better until the
effect size, confidence interval, and seed variance are all reported.
