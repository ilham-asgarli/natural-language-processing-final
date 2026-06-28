"""End-to-end sentiment-analysis benchmark.

Loads the dataset, trains the requested models (SVM/TF-IDF, TextCNN, BERT,
RoBERTa), writes the metric table and figures, and optionally explains the
fine-tuned RoBERTa with SHAP and attention.

Examples
--------
    python main.py                                   # Turkish preset, all four models
    python main.py --preset en                       # English SST-2 benchmark
    python main.py --models svm cnn                   # classical + CNN only
    python main.py --smoke                            # fast sanity run (tiny slice of real data)
    python main.py --models roberta --explain         # fine-tune + explainability
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import matplotlib

matplotlib.use("Agg")

import pandas as pd

import config
from src import plotting as plots
from src.data import load_dataset
from src.models import run_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sentiment-analysis benchmark (SVM, CNN, BERT, RoBERTa)")
    p.add_argument("--preset", choices=list(config.PRESETS), default=config.DEFAULT_PRESET,
                   help=f"language/dataset preset (default {config.DEFAULT_PRESET})")
    p.add_argument("--models", nargs="+", default=config.MODELS, choices=config.MODELS)
    p.add_argument("--dataset", type=Path, default=None, help="local CSV (text,label) to use instead of the preset")
    p.add_argument("--max-samples", type=int, default=None, help="cap dataset size (stratified)")
    p.add_argument("--smoke", action="store_true", help="fast run: tiny model, small stratified slice of real data, 1 epoch")
    p.add_argument("--explain", action="store_true", help="run SHAP + attention on the fine-tuned RoBERTa")
    p.add_argument("--explain-method", choices=["shap", "attention", "both"], default="both")
    p.add_argument("--explain-n", type=int, default=4, help="test examples to explain")
    p.add_argument("--output-dir", type=Path, default=None, help="base dir for results/ and figures/")
    p.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    return p.parse_args()


def summarise(results: dict) -> pd.DataFrame:
    rows = [{"model": key, "name": config.DISPLAY_NAMES[key], **res.metrics}
            for key, res in results.items()]
    return pd.DataFrame(rows)


def save_predictions(key: str, result, dataset, results_dir: Path) -> None:
    pd.DataFrame({
        "text": dataset.test[config.TEXT_COLUMN].to_numpy(),
        "true": [result.label_names[i] for i in result.y_true],
        "pred": [result.label_names[i] for i in result.y_pred],
    }).to_csv(results_dir / f"predictions_{key}.csv", index=False)


def explain_roberta(result, dataset, figures_dir: Path, args) -> None:
    from src.explain import run_explain

    model_dir = (result.artifact or {}).get("model_dir")
    if not model_dir:
        print("[explain] no saved RoBERTa checkpoint; skipping")
        return
    texts = dataset.test[config.TEXT_COLUMN].tolist()[: args.explain_n]
    written = run_explain(model_dir, texts, figures_dir / "explain", method=args.explain_method)
    print(f"[explain] wrote {len(written)} artifact(s) -> {figures_dir / 'explain'}")


def main() -> None:
    args = parse_args()
    preset = config.PRESETS[args.preset]
    base = args.output_dir
    results_dir = (base / "results") if base else config.RESULTS_DIR
    figures_dir = (base / "figures") if base else config.FIGURES_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    max_samples = config.SMOKE["max_samples"] if args.smoke else args.max_samples
    print(f"Preset: {preset.key} — {preset.description}")
    dataset = load_dataset(preset, csv_path=args.dataset,
                           max_samples=max_samples, seed=args.seed)
    print(f"Dataset: {dataset.describe()}")
    plots.plot_class_balance(dataset, figures_dir / "class_balance.png")

    results = {}
    for key in args.models:
        print(f"\n=== {config.DISPLAY_NAMES[key]} ===")
        try:
            result = run_model(key, dataset, preset=preset, seed=args.seed,
                               smoke=args.smoke, output_dir=config.CHECKPOINT_DIR)
        except Exception as exc:  # noqa: BLE001 — one model failing must not sink the run
            print(f"[skip] {key} failed ({type(exc).__name__}: {exc})")
            continue
        results[key] = result
        save_predictions(key, result, dataset, results_dir)
        plots.plot_confusion(result, figures_dir / f"confusion_{key}.png")
        if key == "cnn":
            plots.plot_cnn_history(result, figures_dir / "cnn_training.png")
        if key in ("bert", "roberta"):
            plots.plot_transformer_history(result, figures_dir / f"{key}_training.png")
        print("  " + "  ".join(f"{m}={v:.4f}" for m, v in result.metrics.items()))

    if not results:
        print("\nNo model completed; nothing to summarise.")
        return

    summary = summarise(results)
    summary.to_csv(results_dir / "metrics.csv", index=False)
    plots.plot_benchmark(summary, figures_dir / "benchmark_accuracy.png", metric="accuracy")
    plots.plot_benchmark(summary, figures_dir / "benchmark_f1.png", metric="f1", show_targets=False)
    plots.plot_metric_grid(summary, figures_dir / "metric_grid.png")

    print("\n" + summary.round(4).to_string(index=False))
    best = summary.loc[summary["f1"].idxmax()]
    print(f"\nBest by F1: {best['name']} (F1={best['f1']:.4f}, accuracy={best['accuracy']:.4f})")

    if args.explain and "roberta" in results:
        explain_roberta(results["roberta"], dataset, figures_dir, args)

    print(f"\nDone. Tables -> {results_dir}, figures -> {figures_dir}")


if __name__ == "__main__":
    main()
