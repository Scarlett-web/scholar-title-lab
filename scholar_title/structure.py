import re

import numpy as np


TOKEN = re.compile(r"(?u)\b\w+\b")
FEATURE_NAMES = (
    "characters", "tokens", "mean_token_length", "uppercase_fraction",
    "digit_fraction", "titlecase_fraction", "uppercase_tokens",
    "colons", "hyphens", "commas", "parentheses", "questions",
    "slashes", "periods", "nonalnum_fraction",
)


def tokens(title):
    return TOKEN.findall(title.lower())


def structure_features(titles):
    rows = []
    for title in titles:
        words = TOKEN.findall(title)
        length = max(len(title), 1)
        count = max(len(words), 1)
        rows.append((
            len(title), len(words), sum(map(len, words)) / count,
            sum(c.isupper() for c in title) / length,
            sum(c.isdigit() for c in title) / length,
            sum(w.istitle() for w in words) / count,
            sum(w.isupper() and len(w) > 1 for w in words),
            title.count(":"), sum(title.count(c) for c in "-–—"),
            title.count(","), title.count("(") + title.count(")"),
            title.count("?"), title.count("/"), title.count("."),
            sum(not c.isalnum() and not c.isspace() for c in title) / length,
        ))
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURE_NAMES))
