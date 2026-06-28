"""TextCNN sentiment classifier (Kim, 2014) with randomly-initialised embeddings.

A deliberately light deep-learning baseline: parallel convolutional filters of a
few widths slide over the word embeddings, max-over-time pooling keeps the
strongest activation per filter, and a linear head maps the concatenation to the
class logits. Trained from scratch on the dataset's own vocabulary.
"""
from __future__ import annotations

from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config
from src.data import Dataset
from src.evaluation import ModelResult, make_result
from src.preprocessing import clean_text
from src.utils import get_device, set_seed

PAD, UNK = 0, 1


class Vocab:
    def __init__(self, texts, max_vocab: int):
        counter = Counter(tok for t in texts for tok in clean_text(t).split())
        kept = [word for word, _ in counter.most_common(max_vocab - 2)]
        self.itos = ["<pad>", "<unk>", *kept]
        self.stoi = {word: i for i, word in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(tok, UNK) for tok in clean_text(text).split()][:max_len]
        return ids + [PAD] * (max_len - len(ids))


class TextCNN(nn.Module):
    def __init__(self, vocab_size, num_classes, cfg: config.CNNConfig):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim, padding_idx=PAD)
        self.convs = nn.ModuleList(
            nn.Conv1d(cfg.embed_dim, cfg.num_filters, k) for k in cfg.filter_sizes)
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(cfg.num_filters * len(cfg.filter_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)            # [B, E, L]
        pooled = [F.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))


def _encode_frame(df, vocab: Vocab, max_len: int):
    x = torch.tensor([vocab.encode(t, max_len) for t in df[config.TEXT_COLUMN]], dtype=torch.long)
    y = torch.tensor(df[config.LABEL_COLUMN].to_numpy(), dtype=torch.long)
    return x, y


@torch.no_grad()
def _predict_logits(model, x, device, batch_size=256):
    model.eval()
    out = [model(x[i:i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(out)


def run_cnn(dataset: Dataset, *, preset=None, seed=config.RANDOM_STATE,
            smoke=False, output_dir=None) -> ModelResult:
    set_seed(seed)
    device = get_device()
    cfg = config.CNN
    max_len = config.SMOKE["max_length"] if smoke else cfg.max_length
    epochs = config.SMOKE["epochs"] if smoke else cfg.epochs

    vocab = Vocab(dataset.train[config.TEXT_COLUMN], cfg.max_vocab)
    x_train, y_train = _encode_frame(dataset.train, vocab, max_len)
    x_val, y_val = _encode_frame(dataset.val, vocab, max_len)
    x_test, y_test = _encode_frame(dataset.test, vocab, max_len)

    model = TextCNN(len(vocab), dataset.num_labels, cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=cfg.batch_size, shuffle=True)

    history = {"train_loss": [], "val_accuracy": []}
    for _ in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
        val_pred = _predict_logits(model, x_val, device).argmax(1)
        history["train_loss"].append(running / len(x_train))
        history["val_accuracy"].append((val_pred == y_val).float().mean().item())

    logits = _predict_logits(model, x_test, device)
    y_score = torch.softmax(logits, dim=1).numpy()
    y_pred = logits.argmax(1).numpy()
    return make_result("cnn", y_test.numpy(), y_pred, y_score, dataset.label_names,
                       history=history, artifact=model)
