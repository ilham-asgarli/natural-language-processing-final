"""Fine-tuning of BERT- and RoBERTa-family checkpoints for sentiment analysis.

This is the project's headline method. A pretrained encoder is loaded from the
HuggingFace Hub, a classification head is attached, and the whole network is
fine-tuned on the task with the ``Trainer`` API. ``run_bert`` and ``run_roberta``
are thin wrappers that pick the right checkpoint from the active preset; both
defer to :func:`finetune`.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

import config
from src.data import Dataset
from src.evaluation import make_result
from src.utils import set_seed


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = list(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def _metrics(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    average = "binary" if len(set(labels)) == 2 else "macro"
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average=average, zero_division=0),
    }


def _training_args(output_dir: Path, cfg: config.TransformerConfig, epochs: int,
                   seed: int) -> TrainingArguments:
    # ``evaluation_strategy`` was renamed to ``eval_strategy`` in recent releases;
    # pick whichever the installed version exposes.
    strategy_key = ("eval_strategy"
                    if "eval_strategy" in inspect.signature(TrainingArguments).parameters
                    else "evaluation_strategy")
    kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": cfg.batch_size,
        "per_device_eval_batch_size": cfg.eval_batch_size,
        "learning_rate": cfg.learning_rate,
        "weight_decay": cfg.weight_decay,
        "warmup_ratio": cfg.warmup_ratio,
        "logging_steps": 50,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "fp16": cfg.fp16 and torch.cuda.is_available(),
        "report_to": "none",
        "seed": seed,
        strategy_key: "epoch",
    }
    return TrainingArguments(**kwargs)


def finetune(dataset: Dataset, checkpoint: str, key: str, *, seed=config.RANDOM_STATE,
             smoke=False, output_dir: Path | None = None):
    set_seed(seed)
    cfg = config.TRANSFORMER
    max_len = config.SMOKE["max_length"] if smoke else cfg.max_length
    epochs = config.SMOKE["epochs"] if smoke else cfg.epochs
    output_dir = Path(output_dir or config.CHECKPOINT_DIR) / key

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    def encode(frame):
        return tokenizer(frame[config.TEXT_COLUMN].tolist(), truncation=True, max_length=max_len)

    train_ds = TextDataset(encode(dataset.train), dataset.train[config.LABEL_COLUMN])
    val_ds = TextDataset(encode(dataset.val), dataset.val[config.LABEL_COLUMN])
    test_ds = TextDataset(encode(dataset.test), dataset.test[config.LABEL_COLUMN])

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=dataset.num_labels,
        id2label={i: name for i, name in enumerate(dataset.label_names)},
        label2id={name: i for i, name in enumerate(dataset.label_names)},
    )

    trainer = Trainer(
        model=model,
        args=_training_args(output_dir, cfg, epochs, seed),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_metrics,
    )
    trainer.train()

    logits = trainer.predict(test_ds).predictions
    y_score = torch.softmax(torch.tensor(logits), dim=1).numpy()
    y_pred = y_score.argmax(1)
    y_true = dataset.test[config.LABEL_COLUMN].to_numpy()

    best_dir = output_dir / "best"
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    history = [h for h in trainer.state.log_history if "eval_loss" in h]
    return make_result(key, y_true, y_pred, y_score, dataset.label_names,
                       history={"eval": history},
                       artifact={"checkpoint": checkpoint, "model_dir": str(best_dir)})


def run_bert(dataset: Dataset, *, preset: config.DatasetPreset, seed=config.RANDOM_STATE,
             smoke=False, output_dir=None):
    checkpoint = config.SMOKE["bert_ckpt"] if smoke else preset.bert_ckpt
    return finetune(dataset, checkpoint, "bert", seed=seed, smoke=smoke, output_dir=output_dir)


def run_roberta(dataset: Dataset, *, preset: config.DatasetPreset, seed=config.RANDOM_STATE,
                smoke=False, output_dir=None):
    checkpoint = config.SMOKE["roberta_ckpt"] if smoke else preset.roberta_ckpt
    return finetune(dataset, checkpoint, "roberta", seed=seed, smoke=smoke, output_dir=output_dir)
