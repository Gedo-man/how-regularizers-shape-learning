---
title: ML Ablation Laboratory
emoji: "\U0001F4C8"
colorFrom: yellow
colorTo: green
sdk: static
app_file: report/index.html
pinned: false
---

# CIFAR-10 Ablation Study

This experiment asks whether dropout, weight decay, label smoothing, or
GroupNorm changes test accuracy relative to a fixed baseline.

The public website is deliberately simple:

```text
training -> results/full/training_log.csv -> scripts/build_site.py -> report/
```

There is no web server, database, React application, or notebook runtime.
The static report is ordinary HTML, PNG, GIF, and CSV.

## The four parts

1. `configs/*.yaml` defines one controlled change per condition.
2. `src/train.py` trains one config and seed, flushing one CSV row per epoch.
3. `src/analyze.py` computes seed-level summaries and statistical comparisons.
4. `scripts/build_site.py` turns the CSV into the public static report.

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tests/test_model.py
.venv/bin/python tests/test_analyze.py
```

## Run the 30-epoch study

The complete study is 5 conditions x 3 seeds x 30 epochs: 15 training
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

## Analyze and build the website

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

- The model architecture is fixed across conditions.
- Every treatment changes exactly one config value.
- Train accuracy is recomputed in evaluation mode with clean transforms.
- Confidence intervals use a Student-t critical value across seeds.
- Matched-seed paired p-values are Holm-corrected across comparisons with baseline.
- Three seeds are a minimum demonstration, not strong evidence. Prefer at
  least five seeds before making a serious performance claim.

Do not claim that the numerically best condition is better until the
effect size, confidence interval, and seed variance are all reported.
