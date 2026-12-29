import json
import math
import re
from collections import Counter

import numpy as np
import pandas as pd


def decode(raw):
    return [message or "" for message in json.loads(raw)]


def join_turns(turns):
    return "\n\n".join(turns).strip()


def length_features(text):
    words = len(text.split())
    return {"words": words, "chars": len(text), "tiny": int(words <= 3)}


def compare(group, left, right):
    features = {}
    for key, a in left.items():
        b = right[key]
        name = f"{group}_{key}"
        features[name + "_a"] = a
        features[name + "_b"] = b
        features[name + "_diff"] = a - b
        features[name + "_abs"] = abs(a - b)

        if group == "len" and key != "tiny":
            features[name + "_ratio"] = math.log1p(a) - math.log1p(b)
            features[name + "_sum"] = a + b
            features[name + "_min"] = min(a, b)
            features[name + "_max"] = max(a, b)
    return features


FORMAT = {
    'headings': r'(?m)^\s{0,3}#{1,6}\s+',
    'bullets': r'(?m)^[ \t]*[-+*]\s+',
    'numbered': r'(?m)^[ \t]*\d+[.)]\s+',
    'bold': r'\*\*[^*\n]+\*\*',
    'urls': r'https?://',
    'table_rows': r'(?m)^[ \t]*\|.*\|[ \t]*$',
}


def count_patterns(text, patterns):
    counts = {}
    for name, pattern in patterns.items():
        counts[name] = len(re.findall(pattern, text, flags=re.I))
    return counts


def formatting(text):
    features = count_patterns(text, FORMAT)
    features["lines"] = sum(bool(line.strip()) for line in text.splitlines())
    paragraphs = re.split(r"\n\s*\n", text)
    features["paragraphs"] = sum(bool(p.strip()) for p in paragraphs)
    features["code_blocks"] = text.count(chr(96) * 3) // 2
    features["questions"] = text.count("?")
    return features


STYLE = {
    'disclaimer': r"\bas an? (?:ai|language model)\b",
    'refusal': r"\bi (?:cannot|can['’]t|am unable to)\b",
    'apology': r"\bi (?:apologize|am sorry)\b|\bi['’]m sorry\b",
    'examples': r"\b(?:for example|for instance|such as)\b",
    'steps': r"\bstep[- ]by[- ]step\b",
    'uncertain': r"\b(?:perhaps|might|not sure|it depends)\b",
}


TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


def tokens(s):
    return TOKEN.findall(s.casefold())


def normalize(s):
    return ' '.join(s.casefold().split())


def style(text):
    features = count_patterns(text, STYLE)
    words = tokens(text)
    lines = [normalize(line) for line in text.splitlines() if line.strip()]
    features["unique_frac"] = len(set(words)) / max(1, len(words))
    features["repeat_lines"] = 1 - len(set(lines)) / len(lines) if lines else 0
    opening = re.match(STYLE["disclaimer"], text.lstrip(), re.I)
    features["first_disclaimer"] = int(opening is not None)
    features["digit_frac"] = sum(ch.isdigit() for ch in text) / max(1, len(text))
    return features


def coverage(prompt, answer):
    return len(prompt & answer) / max(1, len(prompt))


def jaccard(left, right):
    return len(left & right) / max(1, len(left | right))


def cosine(left, right):
    dot = sum(count * right[word] for word, count in left.items())
    size_left = math.sqrt(sum(count ** 2 for count in left.values()))
    size_right = math.sqrt(sum(count ** 2 for count in right.values()))
    return dot / max(1, size_left * size_right)


def similarity(prompt, reply):
    return {
        "coverage": coverage(set(prompt), set(reply)),
        "p_jaccard": jaccard(set(prompt), set(reply)),
        "p_cos": cosine(prompt, reply),
    }


def turn_features(replies, last_question):
    sizes = [len(reply.split()) for reply in replies]
    last = set(tokens(replies[-1]))
    openings = {tuple(tokens(reply)[:4]) for reply in replies}
    return {
        "last_words": sizes[-1],
        "mean_words": sum(sizes) / len(sizes),
        "growth": sizes[-1] - sizes[0],
        "empty": sum(not reply.strip() for reply in replies),
        "last_cover": coverage(last_question, last),
        "last_jaccard": jaccard(last_question, last),
        "repeated_openings": len(replies) - len(openings),
    }


def extract(questions, replies_a, replies_b):
    prompt = join_turns(questions)
    a = join_turns(replies_a)
    b = join_turns(replies_b)
    prompt_counts = Counter(tokens(prompt))
    counts_a = Counter(tokens(a))
    counts_b = Counter(tokens(b))
    last_question = set(tokens(questions[-1]))

    row = {"len_p_words": len(prompt.split()), "len_p_chars": len(prompt)}
    row.update(compare("len", length_features(a), length_features(b)))
    row.update(compare("fmt", formatting(a), formatting(b)))
    row.update(compare("style", style(a), style(b)))
    sim_a = similarity(prompt_counts, counts_a)
    sim_b = similarity(prompt_counts, counts_b)
    row.update(compare("sim", sim_a, sim_b))
    turns_a = turn_features(replies_a, last_question)
    turns_b = turn_features(replies_b, last_question)
    row.update(compare("turn", turns_a, turns_b))

    row["sim_ab_cos"] = cosine(counts_a, counts_b)
    row["sim_ab_jaccard"] = jaccard(set(counts_a), set(counts_b))
    row["sim_same"] = int(normalize(a) == normalize(b))
    row["fmt_prompt_code"] = int(bool(re.search(r"\b(code|function|python|sql|javascript)\b", prompt, re.I)))
    row["style_prompt_short"] = int(bool(re.search(r"\b(brief|short|concise|only|one word)\b", prompt, re.I)))

    row["turn_n"] = len(questions)
    row["turn_mismatch"] = int(len(questions) != len(replies_a) or len(questions) != len(replies_b))
    row["turn_last_ab"] = jaccard(set(tokens(replies_a[-1])), set(tokens(replies_b[-1])))
    row["turn_last_change"] = 0
    if len(questions) > 1:
        row["turn_last_change"] = 1 - jaccard(set(tokens(questions[-2])), last_question)

    gaps = [len(x.split()) - len(z.split()) for x, z in zip(replies_a, replies_b)]
    row["turn_mean_abs"] = sum(abs(gap) for gap in gaps) / len(gaps)
    row["turn_longer_diff"] = sum((gap > 0) - (gap < 0) for gap in gaps) / len(gaps)
    return row


def excerpts(turns):
    pieces = []
    for message in turns:
        words = tokens(message)
        if len(words) <= 64:
            pieces.append(words)
        else:
            pieces.extend([words[:40], words[-24:]])
    return pieces


def grams(parts):
    for words in parts:
        for size in (1, 2, 3):
            for start in range(len(words) - size + 1):
                yield tuple(words[start:start + size])


def learn_phrases(indices, documents, seed):
    rng = np.random.default_rng(seed)
    sample = rng.choice(indices, min(len(indices), 3500), replace=False)
    counts = Counter()
    for i in sample:
        a, b = documents[i]
        exclusive = set(grams(a)).symmetric_difference(grams(b))
        counts.update(exclusive)

    minimum = max(2, math.ceil(0.003 * len(sample)))
    chosen = []
    for size in (1, 2, 3):
        candidates = [g for g in counts if len(g) == size and counts[g] >= minimum]
        candidates.sort(key=lambda g: (-counts[g], g))
        chosen.extend(candidates[:18])
    return chosen


def encode_phrases(documents, vocabulary):
    rows = []
    for a, b in documents:
        left = set(grams(a))
        right = set(grams(b))
        rows.append([int(g in left) - int(g in right) for g in vocabulary])

    names = [f"auto_{i:03d}_diff" for i in range(len(vocabulary))]
    return pd.DataFrame(rows, columns=names, dtype="float32")


def swap(frame):
    result = frame.copy()
    for name in frame.columns:
        if name.endswith("_a"):
            result[name] = frame[name[:-2] + "_b"]
        elif name.endswith("_b"):
            result[name] = frame[name[:-2] + "_a"]
        elif name.endswith(("_diff", "_ratio")):
            result[name] = -frame[name]
    return result


def prepare_features(train):
    rows = []
    documents = []
    columns = ["prompt", "response_a", "response_b"]
    for raw in train[columns].itertuples(index=False, name=None):
        prompt, a, b = [decode(field) for field in raw]
        rows.append(extract(prompt, a, b))
        documents.append((excerpts(a), excerpts(b)))
    return pd.DataFrame(rows, dtype="float32"), documents
