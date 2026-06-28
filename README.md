# Text-Classification Sentiment Analysis — RoBERTa Fine-Tuning

Fine-tuning a RoBERTa-family encoder for sentiment analysis and benchmarking it
against an SVM/TF-IDF baseline, a TextCNN and BERT. The default preset targets
**Turkish / multilingual** sentiment with **XLM-RoBERTa** fine-tuned against a
**BERTurk** baseline; an English **SST-2 / `roberta-base`** preset is one flag away.

## Pipeline

| Stage | What runs | Where |
|-------|-----------|-------|
| Data preparation & preprocessing | load → normalise labels → stratified split; Turkish-aware cleaning for the classical models | `src/data.py`, `src/preprocessing.py` |
| Load model (HuggingFace) | `AutoModelForSequenceClassification` + tokenizer | `src/transformer.py` |
| Fine-tuning (domain data) | `Trainer` fine-tune, best checkpoint by val F1 | `src/transformer.py` |
| Benchmarking (vs BERT, SVM) | SVM/TF-IDF, TextCNN, BERT, RoBERTa on one test split | `src/models.py`, `src/cnn.py`, `main.py` |
| Explainability with SHAP | SHAP token attributions + last-layer attention | `src/explain.py` |
| Reporting results | metric table + figures | `results/`, `figures/` |

## Setup

**Windows** — use the `py` launcher (works even when `python` is not on PATH):

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Once the venv is **activated**, `python main.py ...` works on every platform.

> **`'python' is not recognized`?** Python isn't on your PATH. Use the `py`
> launcher instead (`py main.py ...`). For a permanent fix, reinstall Python
> from [python.org](https://www.python.org/downloads/) with **"Add python.exe to
> PATH"** ticked, then open a new terminal.

GPU is strongly recommended for the transformer models; the classical baselines
run comfortably on CPU.

## Data

The Turkish preset uses **[winvoker/turkish-sentiment-analysis-dataset](https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset)**
— roughly 493k real Turkish sentences labelled **positive / negative / neutral**.
The English preset (`--preset en`) uses SST-2 from GLUE.

**In-repo cache.** The first run downloads from the HuggingFace Hub, normalises
to `text,label`, and writes a gzipped cache to `data/<preset>.csv.gz`
(`data/tr.csv.gz` ≈ 30 MB, `data/en.csv.gz` ≈ 2 MB). These files are committed,
so a fresh clone loads the full dataset **offline with no download** — every run
after the first reads the cache. Delete a cache file to force a re-download.

The full set is large, so for practical fine-tuning take a stratified subset:

```bash
python main.py --max-samples 30000      # ~30k stratified rows, all classes
```

Bring your own domain data instead with a `text,label` CSV — labels may be integers
(`0/1/2`) or strings (`positive/negative/notr`, `olumlu/olumsuz`), auto-detected and
encoded:

```bash
python main.py --dataset path/to/reviews.csv
```

If the Hub is unreachable the run stops with a clear, actionable error — pass
`--dataset path/to.csv` to work from a local CSV instead.

## Running

```bash
# full Turkish benchmark, all four models
python main.py

# English SST-2 benchmark (roberta-base vs bert-base-uncased)
python main.py --preset en

# pick a subset of models
python main.py --models svm cnn
python main.py --models roberta bert

# fine-tune RoBERTa and explain its predictions
python main.py --models roberta --explain

# fast sanity run: tiny model on a 400-row slice of the real data, 1 epoch (needs network)
python main.py --smoke
```

Key flags: `--preset {tr,en}`, `--models`, `--dataset`, `--max-samples`,
`--smoke`, `--explain`, `--explain-method {shap,attention,both}`, `--output-dir`, `--seed`.

### Notebook

`notebooks/sentiment_pipeline.ipynb` is a narrated walkthrough with inline
figures; it imports from `src/` and runs on a small slice of the real Turkish
data by default.

## Outputs

`results/` (CSV)
- `metrics.csv` — accuracy / precision / recall / F1 / ROC-AUC per model
- `predictions_<model>.csv` — test text with true and predicted labels

`figures/` (PNG/HTML)
- `benchmark_accuracy`, `benchmark_f1`, `metric_grid` — cross-model comparison
- `confusion_<model>` — per-model confusion matrices
- `cnn_training`, `<transformer>_training` — learning curves
- `explain/shap_report.html`, `explain/attention_*.png` — explainability

The benchmark accuracy chart overlays published literature accuracies
(SVM 78%, CNN 84%, BERT 90%, RoBERTa 94%) as reference markers, kept visually
separate from the measured bars.

## Design notes

- **One test split, fair comparison.** Every model is trained and scored on the
  same stratified split, so the benchmark numbers are directly comparable.
- **Preprocessing where it helps.** Turkish-aware cleaning feeds the TF-IDF and
  CNN vocabularies; the transformers keep raw text and casing for their own
  subword tokenizers (the Turkish BERT checkpoint is cased).
- **Robust runs.** A model that fails (e.g. an OOM on one checkpoint) is skipped
  with a warning rather than sinking the whole benchmark.
- **Reproducible** end to end via a single `--seed` (default 42).

## Structure

```
config.py              paths, dataset presets, model checkpoints, hyperparameters
main.py                CLI orchestrator (benchmark + explainability)
src/
  data.py              load / normalise labels / stratified split
  preprocessing.py     Turkish-aware text cleaning (classical models)
  models.py            SVM/TF-IDF baseline + model dispatch
  cnn.py               TextCNN (Kim, 2014)
  transformer.py       BERT / RoBERTa fine-tuning (HuggingFace Trainer)
  evaluation.py        metrics and the shared result container
  explain.py           SHAP + attention visualisation
  plotting.py          all figures
notebooks/sentiment_pipeline.ipynb
data/                      committed dataset cache (tr.csv.gz, en.csv.gz)
results/  figures/         generated tables and figures
```
