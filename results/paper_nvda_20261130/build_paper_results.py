"""Verify saved NVDA experiments and generate report tables and interactive figures."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "paper_nvda_20261130"
MODELS = ["Baseline (majority)", "Naive Bayes", "Perceptron", "MLP"]
COLORS = ["#6b7280", "#2563eb", "#d97706", "#7c3aed"]
METRICS = {
    "Accuracy": accuracy_score,
    "Balanced Accuracy": balanced_accuracy_score,
    "Precision": precision_score,
    "Recall": recall_score,
    "F1": f1_score,
}


def verify_and_collect(horizon):
    directory = ROOT / "runs" / f"paper_nvda_20261130_h{horizon}"
    config = json.loads((directory / "config.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    snapshot = ROOT / manifest["data"]["snapshot"]
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != manifest["data"]["sha256"]:
        raise ValueError(f"{directory.name}: snapshot hash mismatch")
    prices = pd.read_csv(snapshot, index_col="Date", parse_dates=True)
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("Snapshot dates are not strictly ordered and unique")
    labels = (prices["Close"].shift(-horizon) > prices["Close"]).astype(float)
    labels.iloc[-horizon:] = np.nan
    preds = pd.read_csv(directory / "predictions.csv.gz", parse_dates=["Date"])
    fits = pd.read_csv(directory / "metrics.csv", parse_dates=["Train end"])
    summary = pd.read_csv(directory / "summary.csv", index_col="Model")
    if fits.duplicated(["Window", "Model", "Seed"]).any():
        raise ValueError(f"{directory.name}: duplicate fit metrics")
    if not np.array_equal(preds["y"].to_numpy(), labels.reindex(preds["Date"]).to_numpy()):
        raise ValueError(f"{directory.name}: saved labels do not match snapshot")
    if not preds[["y", "pred"]].isin([0, 1]).all().all() or not np.isfinite(preds["score"]).all():
        raise ValueError(f"{directory.name}: invalid predictions or scores")

    correct = (preds.assign(correct=(preds["y"] == preds["pred"]).astype(float))
               .groupby(["Window", "Date", "Model"])["correct"].mean().unstack("Model"))
    baseline = preds[preds["Model"] == MODELS[0]].set_index(["Window", "Date"]).reindex(correct.index)
    up = baseline["y"].to_numpy() == 1
    n = len(correct)
    block = min(max(10, 2 * horizon), n)
    rng = np.random.default_rng(config["bootstrap_seed"])
    starts = rng.integers(0, n - block + 1, size=(config["n_bootstrap"], -(-n // block)))
    indices = (starts[:, :, None] + np.arange(block)).reshape(config["n_bootstrap"], -1)[:, :n]
    for model in MODELS:
        values = correct[model].to_numpy()
        sampled = values[indices]
        sampled_up = up[indices]
        balanced = 0.5 * ((sampled * sampled_up).sum(axis=1) / sampled_up.sum(axis=1)
                          + (sampled * ~sampled_up).sum(axis=1) / (~sampled_up).sum(axis=1))
        boot = {
            ("Acc CI low", "Acc CI high"): sampled.mean(axis=1),
            ("BA CI low", "BA CI high"): balanced,
            ("Diff CI low", "Diff CI high"): (values - correct[MODELS[0]].to_numpy())[indices].mean(axis=1),
        }
        for columns, samples in boot.items():
            if not np.allclose(summary.loc[model, list(columns)].to_numpy(dtype=float),
                               np.percentile(samples, [2.5, 97.5])):
                raise ValueError(f"{directory.name}: saved {model} interval differs from predictions")

    for row in fits.itertuples(index=False, name=None):
        record = dict(zip(fits.columns, row))
        selection = (
            (preds["Window"] == record["Window"])
            & (preds["Model"] == record["Model"])
            & (preds["Seed"] == record["Seed"])
        )
        part = preds.loc[selection]
        if len(part) != record["Test rows"] or not part["Date"].is_unique:
            raise ValueError(f"{directory.name}: invalid per-fit prediction rows")
        baseline = preds[(preds["Window"] == record["Window"]) & (preds["Model"] == MODELS[0])]
        if not np.array_equal(part["Date"].to_numpy(), baseline["Date"].to_numpy()):
            raise ValueError(f"{directory.name}: model test dates differ from baseline")
        train_pos = prices.index.get_loc(record["Train end"])
        test_pos = prices.index.get_loc(part["Date"].min())
        if train_pos + horizon >= test_pos:
            raise ValueError(f"{directory.name}: training label reaches test period")
        for name, func in METRICS.items():
            opts = {"zero_division": 0} if name in {"Precision", "Recall", "F1"} else {}
            if not np.isclose(record[name], func(part["y"], part["pred"], **opts)):
                raise ValueError(f"{directory.name}: saved {name} differs from predictions")

    rows, matrices = [], []
    for model in MODELS:
        part = preds[preds["Model"] == model]
        seeds = []
        for seed, group in part.groupby("Seed"):
            if group["Date"].duplicated().any():
                raise ValueError(f"{directory.name}: overlapping test dates")
            values = {
                name: func(group["y"], group["pred"],
                           **({"zero_division": 0} if name in {"Precision", "Recall", "F1"} else {}))
                for name, func in METRICS.items()
            }
            tn, fp, fn, tp = confusion_matrix(group["y"], group["pred"], labels=[0, 1]).ravel()
            seeds.append({**values, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
        expected_seeds = config["n_seeds"] if model in {"Perceptron", "MLP"} else 1
        if len(seeds) != expected_seeds:
            raise ValueError(f"{directory.name}: unexpected seed count for {model}")
        averages = pd.DataFrame(seeds).mean()
        for name in ("Accuracy", "Balanced Accuracy"):
            if not np.isclose(averages[name], summary.loc[model, name]):
                raise ValueError(f"{directory.name}: pooled {name} disagrees with summary")
        row = {"Horizon": horizon, "Model": model}
        row.update({name: averages[name] for name in METRICS})
        for name in ("Acc CI low", "Acc CI high", "BA CI low", "BA CI high",
                     "Acc - baseline", "Diff CI low", "Diff CI high"):
            row[name] = summary.loc[model, name]
        row["Test days"] = len(part) // expected_seeds
        rows.append(row)
        matrices.append({"Horizon": horizon, "Model": model, "Seeds": expected_seeds,
                         **{name: averages[name] for name in ("TN", "FP", "FN", "TP")}})
    windows = pd.read_csv(directory / "window_summary.csv")
    return config, manifest, rows, matrices, windows


def write_figures(table, windows):
    fig = make_subplots(rows=3, cols=1, subplot_titles=[f"{h}-day horizon" for h in (5, 10, 20)],
                        vertical_spacing=0.09)
    for col, model in enumerate(MODELS):
        for row, h in enumerate((5, 10, 20), 1):
            scores = table[(table.Horizon == h) & (table.Model == model)].iloc[0]
            fig.add_bar(x=list(METRICS), y=[scores[m] for m in METRICS], name=model,
                        legendgroup=model, showlegend=row == 1, marker_color=COLORS[col],
                        row=row, col=1)
            fig.update_yaxes(range=[0, 1], title_text="Score", row=row, col=1)
    fig.update_layout(title="NVDA: pooled out-of-sample metrics by horizon",
                      barmode="group", height=1100, template="plotly_white")

    ci = make_subplots(rows=1, cols=3, subplot_titles=[f"{h}-day horizon" for h in (5, 10, 20)])
    for col, h in enumerate((5, 10, 20), 1):
        for i, model in enumerate(MODELS[1:]):
            r = table[(table.Horizon == h) & (table.Model == model)].iloc[0]
            ci.add_trace(go.Scatter(
                x=[r["Diff CI low"], r["Diff CI high"]], y=[model, model], mode="lines",
                line={"color": COLORS[i + 1], "width": 3}, showlegend=False,
                hovertemplate="CI endpoint: %{x:.4f}<extra></extra>"), row=1, col=col)
            ci.add_trace(go.Scatter(
                x=[r["Acc - baseline"]], y=[model], mode="markers", marker={"size": 11, "color": COLORS[i + 1]},
                name=model, legendgroup=model, showlegend=col == 1), row=1, col=col)
        ci.add_vline(x=0, line_dash="dash", line_color="gray", row=1, col=col)
        ci.update_xaxes(title_text="Accuracy difference", row=1, col=col)
    ci.update_layout(title="Accuracy minus majority baseline: 95% block-bootstrap intervals",
                     height=460, template="plotly_white")

    wf = make_subplots(rows=1, cols=3, subplot_titles=[f"{h}-day horizon" for h in (5, 10, 20)])
    for col, h in enumerate((5, 10, 20), 1):
        for i, model in enumerate(MODELS):
            data = windows[(windows.Horizon == h) & (windows.Model == model)].sort_values("Window")
            wf.add_trace(go.Scatter(x=data.Window, y=data["Balanced Accuracy"], mode="lines+markers",
                                    name=model, legendgroup=model, showlegend=col == 1,
                                    line={"color": COLORS[i]}), row=1, col=col)
        wf.update_xaxes(title_text="Walk-forward window", dtick=1, row=1, col=col)
        wf.update_yaxes(title_text="Balanced accuracy", range=[0, 1], row=1, col=col)
    wf.update_layout(title="Balanced accuracy across walk-forward windows",
                     height=480, template="plotly_white")
    charts = [pio.to_html(fig, full_html=False, include_plotlyjs=True, config={"responsive": True}),
              pio.to_html(ci, full_html=False, include_plotlyjs=False, config={"responsive": True}),
              pio.to_html(wf, full_html=False, include_plotlyjs=False, config={"responsive": True})]
    html = ("<!doctype html><html><head><meta charset='utf-8'><title>NVDA experiment figures</title>"
            "</head><body><h1>NVDA walk-forward experiments</h1>"
            "<p>Stochastic model scores are averaged across seeds; accuracy intervals use a moving-block "
            "bootstrap. Use each chart's camera button to export a PNG.</p>" + "\n".join(charts) + "</body></html>")
    (OUT / "figures.html").write_text(html, encoding="utf-8")


def common_date_table():
    predictions = {
        h: pd.read_csv(ROOT / "runs" / f"paper_nvda_20261130_h{h}" / "predictions.csv.gz",
                       parse_dates=["Date"])
        for h in (5, 10, 20)
    }
    common = set.intersection(*(set(df["Date"]) for df in predictions.values()))
    if not common:
        raise ValueError("No common test dates")
    rows = []
    for horizon, preds in predictions.items():
        for model in MODELS:
            data = preds[(preds["Model"] == model) & preds["Date"].isin(common)]
            scores = []
            for _, group in data.groupby("Seed"):
                if len(group) != len(common) or not group["Date"].is_unique:
                    raise ValueError(f"{horizon}-day {model}: missing common test dates")
                scores.append({
                    name: func(group["y"], group["pred"],
                               **({"zero_division": 0} if name in {"Precision", "Recall", "F1"} else {}))
                    for name, func in METRICS.items()
                })
            rows.append({"Horizon": horizon, "Model": model, "Test days": len(common),
                         **pd.DataFrame(scores).mean().to_dict()})
    return pd.DataFrame(rows), min(common), max(common)


def markdown_table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def write_report(table, matrices, common, first, last, config, manifests, repeat_text):
    m = manifests[0]
    prices = pd.read_csv(ROOT / m["data"]["snapshot"], parse_dates=["Date"]).set_index("Date")
    returns = prices["Close"].pct_change()
    largest_date = returns.abs().idxmax()
    convergence = []
    for horizon in (5, 10, 20):
        metrics = pd.read_csv(ROOT / "runs" / f"paper_nvda_20261130_h{horizon}" / "metrics.csv")
        mlp = metrics[metrics["Model"] == "MLP"]["Converged"]
        convergence.append(f"{horizon}-day: {int((mlp == 0).sum())}/{len(mlp)}")
    models = table[table["Model"] != MODELS[0]]
    comparison = (
        "All three models' accuracy was below the majority baseline at each horizon; all nine paired difference "
        "intervals lie below zero."
        if (models["Diff CI high"] < 0).all()
        else "See the paired difference intervals above for each model's accuracy relative to the baseline."
    )
    balanced = (
        "Every model's balanced-accuracy interval contains 0.5."
        if ((models["BA CI low"] <= 0.5) & (models["BA CI high"] >= 0.5)).all()
        else "See `comparison.csv` for each model's balanced-accuracy interval relative to 0.5."
    )
    score_rows = [
        [r["Horizon"], r["Model"], *(f"{r[k]:.4f}" for k in METRICS),
         f"{r['Acc - baseline']:+.4f}", f"[{r['Diff CI low']:+.4f}, {r['Diff CI high']:+.4f}]"]
        for _, r in table.iterrows()
    ]
    matrix_rows = [
        [r["Horizon"], r["Model"], *(f"{r[k]:.1f}" for k in ("TN", "FP", "FN", "TP"))]
        for _, r in matrices.iterrows()
    ]
    common_rows = [
        [r["Horizon"], r["Model"], *(f"{r[k]:.4f}" for k in METRICS)]
        for _, r in common.iterrows()
    ]
    windows = "\n".join(
        f"- {cfg_h}-day: " + "; ".join(f"W{w}: {start} to {end}" for w, start, end in manifest["windows"])
        for cfg_h, manifest in zip((5, 10, 20), manifests)
    )
    text = f"""# NVIDIA walk-forward experiment results

## Design and provenance

- Snapshot: `{m['data']['snapshot']}`; SHA-256 `{m['data']['sha256']}`.
- {m['data']['rows']:,} adjusted daily price rows, {m['data']['first']} to {m['data']['last']}; five expanding test windows; the first {config['initial_train_fraction']:.0%} of feature history is training-only.
- All horizons use the same snapshot and window start dates. Longer horizons lose the final unlabeled days; the common-date table below uses exactly the same {common['Test days'].iloc[0]:,} dates, {first:%Y-%m-%d} to {last:%Y-%m-%d}, at every horizon.
- Training-only, four-fold walk-forward grid search selects hyperparameters independently within each window. Perceptron and MLP use {config['n_seeds']} seeds; Naive Bayes and the training-majority baseline are deterministic. No settings were selected using the corresponding final test block.
- Git commit `{m['git']['commit']}`; Python {m['environment']['python']}; scikit-learn {m['environment']['scikit-learn']}; pandas {m['environment']['pandas']}; NumPy {m['environment']['numpy']}. Each run's manifest records the environment, grids and window boundaries.
- {repeat_text}

## Pooled test results

Scores are computed over all out-of-sample test days. Precision, recall and F1 use Up as the positive class. For stochastic models, every score is the mean of the corresponding pooled per-seed score; it is not the score of a majority-vote ensemble.
The final column is a paired accuracy-minus-baseline 95% moving-block-bootstrap interval ({config['n_bootstrap']:,} resamples; blocks of 10, 20 and 40 test days for the 5-, 10- and 20-day horizons). Accuracy and balanced-accuracy intervals are also in `comparison.csv`.

{markdown_table(["Horizon", "Model", "Accuracy", "Balanced accuracy", "Precision", "Recall", "F1", "Accuracy − baseline", "Difference 95% CI"], score_rows)}

## Confusion matrices

Rows are actual class and columns are predicted class: `[[TN, FP], [FN, TP]]`, with Down=0 and Up=1. These are counts pooled across test windows and then averaged across seeds; fractional counts are therefore expected. Because precision, recall and F1 are averaged per seed, they need not equal metrics calculated from the averaged matrix.

{markdown_table(["Horizon", "Model", "TN", "FP", "FN", "TP"], matrix_rows)}

## Exactly aligned test dates

This sensitivity table uses the same dates at every horizon; labels still differ by horizon. Bootstrap intervals above use each run's full available test period, not this common subset.

{markdown_table(["Horizon", "Model", "Accuracy", "Balanced accuracy", "Precision", "Recall", "F1"], common_rows)}

## Test windows

{windows}

## Interpretation and limitations

The majority baseline is essential because Up and Down are not necessarily equally common. Balanced accuracy of 0.5 is the majority baseline's chance-level reference even when its ordinary accuracy is higher. The difference intervals compare model accuracy with the baseline on the same resampled days; they do not establish a paired difference between horizons or models.

{comparison} {balanced} These findings describe the chosen historical sample, not performance in every market.

MLP fits reaching the iteration cap: {", ".join(convergence)}. This could affect the resulting predictions. The snapshot's largest absolute daily close-to-close move is {returns.loc[largest_date]:+.1%} on {largest_date:%Y-%m-%d}; its source was not independently audited for errors.

The windows are historical and sequential; later training incorporates earlier periods. Overlapping future-return labels make adjacent observations dependent. Block-bootstrap intervals describe uncertainty within this observed history, conditional on the fitted predictions; they do not include future market uncertainty, uncertainty from retraining, or a correction for testing multiple models. Volatility-regime comparisons are descriptive. Inspect convergence in each `metrics.csv` and `report.txt`. These are directional predictions, not trading returns; costs, slippage and profitability are not evaluated.

## Files and reproduction

- `comparison.csv`: full precision scores and saved confidence intervals.
- `comparison_common_dates.csv`: scores recalculated on exactly the common test dates.
- `confusion_matrices.csv`: pooled per-seed average confusion counts and seed counts.
- `window_metrics.csv`: seed-averaged per-window scores.
- `figures.html`: self-contained interactive performance, confidence-interval and window charts; use the camera button on each chart to export a PNG.
- `figure_metrics.png`, `figure_baseline_ci.png`, `figure_windows.png`: high-resolution PNG exports of those charts.
- `requirements-actual.txt`: installed package versions.
- Each `runs/paper_nvda_20261130_h{{5,10,20}}/` folder contains configuration, manifest, predictions, fit metrics, grid results and summaries.

From the project root, after restoring the recorded environment and checking the snapshot hash, reproduce a run and rebuild this report:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python experiment.py repeat paper_nvda_20261130_h5 --name paper_nvda_20261130_h5_repeat_2 --n-jobs 4
python results/paper_nvda_20261130/build_paper_results.py
```

Changing the repeat name avoids overwriting saved runs. Run the same command with `h10` and `h20` to repeat the other horizons.
"""
    (OUT / "report.md").write_text(text, encoding="utf-8")


def main():
    runs = [verify_and_collect(h) for h in (5, 10, 20)]
    configs = [{k: v for k, v in cfg.items() if k != "horizon"} for cfg, *_ in runs]
    manifests = [m for _, m, *_ in runs]
    if any(c != configs[0] for c in configs[1:]):
        raise ValueError("Experiment configurations differ beyond horizon")
    if len({m["data"]["sha256"] for m in manifests}) != 1:
        raise ValueError("Experiments used different snapshots")
    starts = [[w[1] for w in m["windows"]] for m in manifests]
    if any(s != starts[0] for s in starts[1:]):
        raise ValueError("Test-window starts differ")
    ends = [[w[2] for w in m["windows"][:-1]] for m in manifests]
    if any(e != ends[0] for e in ends[1:]):
        raise ValueError("Non-final test-window end dates differ")
    table = pd.DataFrame([row for _, _, rows, _, _ in runs for row in rows])
    matrices = pd.DataFrame([row for _, _, _, rows, _ in runs for row in rows])
    windows = pd.concat([frame.assign(Horizon=h) for h, (_, _, _, _, frame) in zip((5, 10, 20), runs)])
    common, first, last = common_date_table()
    original = ROOT / "runs" / "paper_nvda_20261130_h5"
    repeated = ROOT / "runs" / "paper_nvda_20261130_h5_repeat"
    repeat_text = "A full 5-day repeat is not available for comparison."
    if repeated.is_dir():
        for filename in ("metrics.csv", "predictions.csv.gz", "summary.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(original / filename),
                                          pd.read_csv(repeated / filename), check_exact=True)
        repeat_text = ("A full 5-day repeat (`runs/paper_nvda_20261130_h5_repeat`) exactly matched "
                       "the original fit metrics, predictions and bootstrap summary.")
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "comparison.csv", index=False, float_format="%.8f")
    matrices.to_csv(OUT / "confusion_matrices.csv", index=False, float_format="%.4f")
    windows.to_csv(OUT / "window_metrics.csv", index=False, float_format="%.8f")
    common.to_csv(OUT / "comparison_common_dates.csv", index=False, float_format="%.8f")
    write_figures(table, windows)
    write_report(table, matrices, common, first, last, runs[0][0], manifests, repeat_text)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nConfusion matrices (mean counts across seeds):")
    print(matrices.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nCommon test dates: {first:%Y-%m-%d} to {last:%Y-%m-%d}; {common['Test days'].iloc[0]} dates.")
    print(f"\nVerified labels, per-fit metrics, gaps, snapshot hashes, pooled scores and bootstrap intervals; wrote {OUT}")


if __name__ == "__main__":
    main()
