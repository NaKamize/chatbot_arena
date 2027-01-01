import json

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from scipy.special import expit
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

from arena_features import decode, join_turns, prepare_features, encode_phrases, swap

hf_logging.disable_progress_bar()
FIELDS = ["prompt", "response_a", "response_b"]


def keep_ends(ids):
    if len(ids) <= 512:
        return ids
    return ids[:341] + ids[-171:]


@torch.inference_mode()
def embed(values, prefix, tokenizer, encoder, device):
    vectors = np.zeros((len(values), encoder.config.hidden_size), dtype=np.float32)
    for start in range(0, len(values), 2000):
        active = [i for i in range(start, min(start + 2000, len(values))) if values[i]]
        if not active:
            continue
        texts = [prefix + values[i] for i in active]
        ids = tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        order = np.argsort([len(row) for row in ids])
        for offset in range(0, len(order), 32):
            indices = order[offset:offset + 32]
            rows = [{"input_ids": keep_ends(ids[i])} for i in indices]
            batch = tokenizer.pad(rows, padding=True, return_attention_mask=True,
                                  return_tensors="pt", verbose=False).to(device)
            hidden = encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (hidden.float() * mask).sum(1) / mask.sum(1)
            pooled = nn.functional.normalize(mean, dim=1)
            vectors[[active[i] for i in indices]] = pooled.cpu().numpy()
    return vectors


def row_similarity(left, right):
    return (left * right).sum(axis=1).clip(-1, 1)


def semantic_features(prompt, a, b):
    pa = row_similarity(prompt, a)
    pb = row_similarity(prompt, b)
    return pd.DataFrame({
        "relevance_a": pa,
        "relevance_b": pb,
        "relevance_diff": pa - pb,
        "relevance_abs": np.abs(pa - pb),
        "relevance_mean": (pa + pb) / 2,
        "answer_similarity": row_similarity(a, b),
    })


def embedding_inputs(prompt, a, b):
    similarity = semantic_features(prompt, a, b)
    gap = similarity[["relevance_diff"]].to_numpy()
    symmetric = similarity[["answer_similarity", "relevance_abs", "relevance_mean"]].to_numpy()

    difference = a - b
    winner = np.column_stack([gap, difference, prompt * difference])
    tie = np.column_stack([symmetric, np.abs(difference), prompt, (a + b) / 2])
    return winner, tie


def prepare_baseline(frame, e5_dir, device):
    tokenizer = AutoTokenizer.from_pretrained(e5_dir, local_files_only=True)
    encoder = AutoModel.from_pretrained(e5_dir, local_files_only=True).to(device).eval()
    vectors = []
    for field in FIELDS:
        texts = frame[field].map(decode).map(join_turns).tolist()
        prefix = "query: " if field == "prompt" else "passage: "
        vectors.append(embed(texts, prefix, tokenizer, encoder, device))
    features, documents = prepare_features(frame)
    return features, documents, vectors


def component_features(folder, vectors):
    with np.load(folder / "pca.npz") as pca:
        axes = pca["components"].T
        center = pca["mean"] @ axes
    p, a, b = [v @ axes - center for v in vectors]
    columns = {}
    for j in range(p.shape[1]):
        name = f"pc{j + 1:02d}"
        columns[name + "_prompt"] = p[:, j]
        columns[name + "_a"] = a[:, j]
        columns[name + "_b"] = b[:, j]
        columns[name + "_diff"] = a[:, j] - b[:, j]
        columns[name + "_abs"] = np.abs(a[:, j] - b[:, j])
    return pd.DataFrame(columns)


def load_catboost(path):
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


def logistic(path, inputs):
    with np.load(path) as params:
        x = (inputs - params["mean"]) / params["scale"]
        return expit(x @ params["coef"] + params["bias"])


def combine_probabilities(p_tie, p_a_if_decided):
    p_a = (1 - p_tie) * p_a_if_decided
    p_b = (1 - p_tie) * (1 - p_a_if_decided)
    return np.column_stack([p_a, p_b, p_tie])


def predict_baseline(folder, inputs):
    features, documents, vectors = inputs
    vocabulary = json.loads((folder / "vocabulary.json").read_text(encoding="utf-8"))
    phrases = encode_phrases(documents, [tuple(g) for g in vocabulary])
    semantic = semantic_features(*vectors)
    base = pd.concat([features, phrases, semantic], axis=1)
    full = pd.concat([base, component_features(folder, vectors)], axis=1)

    model = load_catboost(folder / "multi.cbm")
    ab = model.predict_proba(full)
    ba = model.predict_proba(swap(full))
    multi = (ab + ba[:, [1, 0, 2]]) / 2

    tie = load_catboost(folder / "tie.cbm")
    winner = load_catboost(folder / "winner.cbm")

    def predict_pair(x):
        return combine_probabilities(tie.predict_proba(x)[:, 1], winner.predict_proba(x)[:, 1])

    pair = (predict_pair(base) + predict_pair(swap(base))[:, [1, 0, 2]]) / 2
    winner_x, tie_x = embedding_inputs(*vectors)
    lr = combine_probabilities(logistic(folder / "lr_tie.npz", tie_x),
                               logistic(folder / "lr_winner.npz", winner_x))
    return multi, pair, lr

def shorten(ids, limit):
    if len(ids) <= limit:
        return ids
    head = 2 * limit // 3
    return ids[:head] + ids[-(limit - head):]


def prepare_tokens(frame, tokenizer):
    def tokenize(raw):
        text = join_turns(decode(raw))
        ids = tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        return ids or [tokenizer.unk_token_id]

    tokens = []
    for row in frame[FIELDS].itertuples(index=False, name=None):
        p, a, b = [tokenize(value) for value in row]
        p = shorten(p, 96)
        free = 512 - 4 - len(p)
        half = free // 2
        a_limit = max(half, free - len(b))
        b_limit = max(half, free - len(a))
        tokens.append((p, shorten(a, a_limit), shorten(b, b_limit)))
    return tokens


def make_batch(rows, tok, order, device):
    inputs, parts = [], []
    sep = [tok.sep_token_id]
    for p, a, b in rows:
        if order == "BA":
            a, b = b, a
        ids = [tok.cls_token_id] + p + sep + a + sep + b + sep
        part = [0] * (len(p) + 2) + [1] * len(a) + [0] + [2] * len(b) + [0]
        inputs.append(torch.tensor(ids))
        parts.append(torch.tensor(part))
    x = pad_sequence(inputs, batch_first=True, padding_value=tok.pad_token_id)
    part = pad_sequence(parts, batch_first=True)
    return x.to(device), part.to(device)


class PreferenceModel(nn.Module):
    def __init__(self, e5_dir):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(e5_dir, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(e5_dir, local_files_only=True)
        self.encoder.embeddings.requires_grad_(False)
        self.head = nn.Linear(3 * self.encoder.config.hidden_size, 3)

    def load_fold(self, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        expected = {name for name, p in self.named_parameters() if p.requires_grad}
        if set(weights) != expected:
            raise ValueError(f"Incomplete or incompatible checkpoint: {path.name}")
        self.load_state_dict(weights, strict=False)
        self.eval()

    def forward(self, x, part):
        mask = x.ne(self.tokenizer.pad_token_id)
        h = self.encoder(input_ids=x, attention_mask=mask).last_hidden_state

        def mean_for(k):
            selected = (part == k).unsqueeze(-1)
            return (h * selected).sum(1) / selected.sum(1)

        a, b = mean_for(1), mean_for(2)
        return self.head(torch.cat([a, b, (a - b).abs()], dim=1))


@torch.inference_mode()
def predict_order(model, tokens, order):
    device = model.head.weight.device
    batches = []
    for start in range(0, len(tokens), 8):
        x, part = make_batch(tokens[start:start + 8], model.tokenizer, order, device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x, part)
        batches.append(logits.float().softmax(dim=1).cpu().numpy())
    p = np.vstack(batches).astype("float64")
    return p / p.sum(axis=1, keepdims=True)
