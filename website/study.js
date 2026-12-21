/** Draws the figures of the study from the saved CSV files. */
import { ci95, csv, figure, fixed, lineChart, mean, percent, rowChart } from "./charts.js";

const $ = (id) => document.getElementById(id);
const SETTINGS = [
  { id: "baseline", name: "Baseline", color: "var(--s1)" },
  { id: "weight_decay", name: "Weight decay", color: "var(--s2)" },
  { id: "label_smoothing", name: "Label smoothing", color: "var(--s3)" },
  { id: "dropout", name: "Dropout", color: "var(--s4)" },
];
const once = {};
const load = (name) => (once[name] ??= csv(`data/study/${name}.csv`));
const group = (rows, id) => rows.filter((r) => r.config === id);

/** Fills a select from { key: { name } } and draws now and after every change. */
function choice(id, options, draw) {
  $(id).innerHTML = Object.entries(options).map(([key, o]) => `<option value="${key}">${o.name}</option>`).join("");
  $(id).addEventListener("change", () => draw(options[$(id).value], $(id).value));
  return draw(Object.values(options)[0], Object.keys(options)[0]);
}

const bySeed = (runs, key, format, xLabel) => ({
  xLabel,
  format,
  rows: SETTINGS.map((s) => {
    const values = group(runs, s.id).map((r) => r[key]);
    const m = mean(values);
    return { ...s, values, mean: m, lo: m - ci95(values), hi: m + ci95(values) };
  }),
});

figure("accuracy", async (el) => rowChart(el, bySeed(await load("run_summary"), "test_accuracy", percent(1), "Test accuracy")));
figure("forgetting", async (el) => rowChart(el, bySeed(await load("run_summary"), "mean_forgetting_count", fixed(1), "Events per image")));
figure("never", async (el) => rowChart(el, bySeed(await load("run_summary"), "never_learned_fraction", percent(1), "Share of training images")));

const DAMAGE = {
  gaussian_noise_accuracy: { name: "Noise" },
  gaussian_blur_accuracy: { name: "Blur" },
  brightness_accuracy: { name: "Brighter" },
  test_accuracy: { name: "Undamaged" },
};
figure("damage", async (el) => {
  const runs = await load("run_summary");
  choice("damage-pick", DAMAGE, (o, key) => rowChart(el, bySeed(runs, key, percent(1), "Test accuracy")));
});

const CURVES = {
  validation_acc: { name: "Validation accuracy", format: percent(0) },
  clean_train_acc: { name: "Training accuracy", format: percent(0) },
  validation_ece: { name: "Calibration error (ECE)", format: fixed(3) },
  validation_nll: { name: "Negative log-likelihood", format: fixed(2) },
  parameter_l2_norm: { name: "Size of the weights (L2 norm)", format: fixed(0) },
  validation_pooled_separation: { name: "Class separation", format: fixed(2) },
  validation_mean_margin: { name: "Mean margin", format: fixed(1) },
};
figure("curves", async (el) => {
  const log = await load("epoch_log");
  choice("curve-pick", CURVES, (o, key) =>
    lineChart(el, {
      xLabel: "Epoch",
      yLabel: o.name,
      format: o.format,
      series: SETTINGS.map((s) => ({
        ...s,
        points: Array.from({ length: 30 }, (_, i) => {
          const v = group(log, s.id).filter((r) => r.epoch === i + 1).map((r) => r[key]);
          return { x: i + 1, y: mean(v), lo: Math.min(...v), hi: Math.max(...v) };
        }),
      })),
    })
  );
});

const points = (v) => fixed(1)(v * 100);
const EFFECTS = {
  test_accuracy: { name: "Test accuracy (percentage points)", format: points },
  validation_ece: { name: "Calibration error, ECE (lower is better)", format: fixed(3) },
  validation_nll: { name: "Negative log-likelihood (lower is better)", format: fixed(3) },
  parameter_l2_norm: { name: "Size of the weights (L2 norm)", format: fixed(1) },
  validation_pooled_separation: { name: "Class separation", format: fixed(2) },
  median_first_learning_epoch: { name: "Median epoch of first learning", format: fixed(1) },
  mean_forgetting_count: { name: "Forgetting events per image", format: fixed(2) },
  never_learned_fraction: { name: "Never learned (percentage points)", format: points },
};
figure("effects", async (el) => {
  const pairs = await load("paired_comparisons");
  choice("effect-pick", EFFECTS, (o, key) =>
    rowChart(el, {
      xLabel: "Difference from the baseline",
      format: o.format,
      zero: true,
      rows: SETTINGS.slice(1).map((s) => {
        const r = pairs.find((p) => p.metric === key && p.config === s.id);
        return { ...s, mean: r.mean_difference, lo: r.mean_difference - r.ci95_half_width, hi: r.mean_difference + r.ci95_half_width };
      }),
    })
  );
});

figure("reliability", async (el) => {
  const bins = await load("reliability");
  lineChart(el, {
    xLabel: "Confidence (middle of the bin)",
    yLabel: "Accuracy minus confidence, percentage points",
    format: (v) => fixed(0)(v * 100),
    xFormat: percent(0),
    x: [0.2, 1],
    zero: true,
    dots: true,
    series: SETTINGS.map((s) => ({ ...s, points: group(bins, s.id).filter((b) => b.count >= 100).map((b) => ({ x: (b.bin + 0.5) / 15, y: b.accuracy - b.mean_confidence })) })),
  });
});

const PROBES = Object.fromEntries(SETTINGS.map((s) => [s.id, s]));
figure("probes", async (el) => {
  const rows = (await load("representation_results")).filter((r) => r.layer === "pooled").sort((a, b) => a.epoch - b.epoch);
  choice("probe-pick", PROBES, (o, id) => {
    const line = (name, color, key) => ({ name, color, points: group(rows, id).map((r) => ({ x: r.epoch, y: r[key] })) });
    lineChart(el, {
      xLabel: "Epoch",
      yLabel: "Probe accuracy",
      format: percent(0),
      y: [0.4, 1],
      dots: true,
      series: [line("Animal or vehicle", "var(--s1)", "coarse_validation_accuracy"), line("Ten classes", "var(--s2)", "fine_validation_accuracy")],
    });
  });
});

/** Cross-entropy against a smoothed target when the other nine classes share 1 - p evenly. */
const K = 10;
const loss = (p, eps) => {
  const right = 1 - eps + eps / K;
  return -right * Math.log(p) - (1 - right) * Math.log((1 - p) / (K - 1));
};
function smooth() {
  const eps = Number($("eps").value);
  const best = 1 - eps + eps / K;
  $("eps-out").textContent = eps.toFixed(2);
  $("eps-note").textContent = eps ? `With ε = ${eps.toFixed(2)} the lowest loss is at ${(best * 100).toFixed(1)}%.` : "Without smoothing the loss falls all the way to 100%.";
  const grid = Array.from({ length: 109 }, (_, i) => 0.45 + i * 0.005).concat(0.995, 0.999).filter((p, i, a) => a.indexOf(p) === i && p < 1).sort((a, b) => a - b);
  const line = (name, color, e) => ({ name, color, points: grid.map((p) => ({ x: p, y: loss(p, e) })) });
  lineChart($("smooth"), { xLabel: "Probability of the right class", yLabel: "Loss", xFormat: percent(1), y: [0, 2], height: 300, series: [line("Normal labels", "var(--s1)", 0), ...(eps ? [line(`Smoothed labels, ε = ${eps.toFixed(2)}`, "var(--s3)", eps)] : [])] });
}
$("eps").addEventListener("input", smooth);
smooth();
