"""Classical baseline (SVM over TF-IDF) and the model dispatch registry.

The heavier runners — TextCNN and the transformer fine-tuners — live in their
own modules and are imported lazily so the SVM path has no torch dependency.
Every runner shares one signature, ``runner(dataset, *, preset, seed, smoke,
output_dir) -> ModelResult``, which lets the benchmark loop treat them alike.
"""
from __future__ import annotations

from dataclasses import replace

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config
from src.data import Dataset, texts_labels
from src.evaluation import ModelResult, make_result, softmax
from src.preprocessing import clean_text


def build_svm(cfg: config.SVMConfig = config.SVM, seed: int = config.RANDOM_STATE) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            lowercase=False,  # clean_text already lower-cases (Turkish-aware)
            ngram_range=cfg.ngram_range,
            max_features=cfg.max_features,
            min_df=cfg.min_df,
            sublinear_tf=cfg.sublinear_tf,
        )),
        ("svm", LinearSVC(C=cfg.C, random_state=seed)),
    ])


def run_svm(dataset: Dataset, *, preset=None, seed=config.RANDOM_STATE,
            smoke=False, output_dir=None) -> ModelResult:
    # On a small corpus a document-frequency cut-off discards the very words that
    # carry the sentiment, so relax it when there is little training data.
    cfg = config.SVM if len(dataset.train) >= 500 else replace(config.SVM, min_df=1)
    pipe = build_svm(cfg, seed=seed)
    x_train, y_train = texts_labels(dataset.train)
    x_test, y_test = texts_labels(dataset.test)

    pipe.fit(x_train, y_train)
    y_pred = pipe.predict(x_test)
    y_score = softmax(pipe.decision_function(x_test))
    return make_result("svm", y_test, y_pred, y_score, dataset.label_names, artifact=pipe)


def get_runner(key: str):
    if key == "svm":
        return run_svm
    if key == "cnn":
        from src.cnn import run_cnn
        return run_cnn
    if key in ("bert", "roberta"):
        from src.transformer import run_bert, run_roberta
        return {"bert": run_bert, "roberta": run_roberta}[key]
    raise ValueError(f"unknown model '{key}', expected one of {config.MODELS}")


def run_model(key: str, dataset: Dataset, *, preset=None, seed=config.RANDOM_STATE,
              smoke=False, output_dir=None) -> ModelResult:
    runner = get_runner(key)
    return runner(dataset, preset=preset, seed=seed, smoke=smoke, output_dir=output_dir)
