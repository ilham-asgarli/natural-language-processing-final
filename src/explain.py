"""Explainability for the fine-tuned transformer: SHAP and attention.

Two complementary views of *why* the model decided as it did. SHAP attributes the
prediction to individual tokens via game-theoretic Shapley values; the attention
view reads the last-layer weights from the classification token to every other
token. Both load a saved checkpoint produced by ``transformer.finetune``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def load_pipeline(model_dir: str):
    from transformers import pipeline

    return pipeline("text-classification", model=model_dir, tokenizer=model_dir,
                    top_k=None, function_to_apply="softmax")


def shap_report(model_dir: str, texts: list[str], out_html: Path) -> Path:
    """Token-level SHAP attributions for each text, written as a single HTML page."""
    import shap

    clf = load_pipeline(model_dir)
    explainer = shap.Explainer(clf)
    shap_values = explainer(texts)

    blocks = [shap.plots.text(shap_values[i], display=False) for i in range(len(texts))]
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(
        "<html><head><meta charset='utf-8'><title>SHAP — sentiment</title></head><body>"
        "<h2>SHAP token attributions</h2>" + "<hr/>".join(blocks) + "</body></html>",
        encoding="utf-8",
    )
    return out_html


def attention_figure(model_dir: str, text: str, out_png: Path, max_length: int = 64) -> Path:
    """Bar plot of last-layer attention from the [CLS]/<s> token to each token."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, output_attentions=True, attn_implementation="eager").eval()

    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    with torch.no_grad():
        attentions = model(**enc).attentions[-1][0]  # [heads, T, T]
    weights = attentions.mean(0)[0].numpy()          # mean heads, query = first token
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])

    display = [t.replace("Ġ", "").replace("▁", "").replace("##", "") or t for t in tokens]
    fig, ax = plt.subplots(figsize=(max(6, len(tokens) * 0.42), 3.4))
    ax.bar(range(len(tokens)), weights, color="#c0392b")
    ax.set_xticks(range(len(tokens)), display, rotation=60, ha="right", fontsize=9)
    ax.set_ylabel("attention from [CLS]")
    ax.set_title("Last-layer attention")
    ax.spines[["top", "right"]].set_visible(False)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return out_png


def run_explain(model_dir: str, texts: list[str], out_dir: Path, method: str = "both") -> list[Path]:
    out_dir = Path(out_dir)
    written: list[Path] = []
    if method in ("shap", "both"):
        try:
            written.append(shap_report(model_dir, texts, out_dir / "shap_report.html"))
        except Exception as exc:  # noqa: BLE001
            print(f"[explain] SHAP skipped ({type(exc).__name__}: {exc})")
    if method in ("attention", "both"):
        for i, text in enumerate(texts):
            try:
                written.append(attention_figure(model_dir, text, out_dir / f"attention_{i}.png"))
            except Exception as exc:  # noqa: BLE001
                print(f"[explain] attention skipped for example {i} ({type(exc).__name__}: {exc})")
    return written
