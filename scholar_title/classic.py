import zlib
from collections import Counter

import numpy as np
from scipy.special import logsumexp
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .decision import binary_labels, title_margins
from .structure import structure_features, tokens


POOL = {
    "M6": ("mean",),
    "M7": ("mean", "max", "min"),
    "M8": ("mean", "max", "min", "weighted", "format"),
    "max": ("max",),
    "min": ("min",),
    "multi_weighted": ("mean", "max", "min", "weighted"),
    "multi_format": ("mean", "max", "min", "format"),
    "format_only": ("format",),
}
MODELS = tuple(f"M{i}" for i in range(6)) + tuple(POOL)


class HandNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, x, y):
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
        labels = binary_labels(y)
        self.classes_, counts = np.unique(labels, return_counts=True)
        self.class_log_prior_ = np.log(counts / counts.sum())
        masses = np.vstack([
            np.asarray(x[labels == label].sum(axis=0)).ravel()
            for label in self.classes_
        ]).astype(np.float64)
        masses += self.alpha
        self.feature_log_prob_ = np.log(masses) - np.log(masses.sum(1))[:, None]
        return self

    def joint(self, x):
        return x @ self.feature_log_prob_.T + self.class_log_prior_

    def predict_proba(self, x):
        scores = self.joint(x)
        return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))

    def predict(self, x):
        return self.classes_[self.joint(x).argmax(1)]


class TokenCorpus:
    def __init__(self, titles):
        self.titles = titles

    def __iter__(self):
        return (tokens(title) for title in self.titles)


def stable_hash(word):
    return zlib.crc32(word.encode("utf-8"))


def train_vectors(titles, seed, dimension=100):
    from gensim.models import Word2Vec

    corpus = TokenCorpus(titles)
    vectors = Word2Vec(
        sentences=corpus, vector_size=dimension, min_count=2, sg=1,
        negative=5, window=5, epochs=10, workers=1, seed=seed,
        hashfxn=stable_hash,
    ).wv
    df = Counter()
    for sentence in corpus:
        df.update(set(sentence))
    idf = np.asarray([
        1 + np.log((1 + len(titles)) / (1 + df[word]))
        for word in vectors.index_to_key
    ], dtype=np.float32)
    return vectors, idf


def pooled(titles, vectors, idf, methods):
    dim = vectors.vector_size
    matrix = np.zeros((len(titles), dim * len(methods)), dtype=np.float32)
    for row, title in enumerate(titles):
        indices = [
            vectors.key_to_index[word] for word in tokens(title)
            if word in vectors.key_to_index
        ]
        if not indices:
            continue
        words = vectors.vectors[indices]
        for j, method in enumerate(methods):
            if method == "weighted":
                # Repeated tokens contribute their TF through repeated rows.
                value = np.average(words, axis=0, weights=idf[indices])
            else:
                value = getattr(words, method)(axis=0)
            matrix[row, j * dim:(j + 1) * dim] = value
    return matrix


def lexical(name):
    word = dict(tokenizer=tokens, token_pattern=None, lowercase=False)
    if name == "M1":
        return CountVectorizer(**word)
    word_tfidf = TfidfVectorizer(
        **word, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
        max_features=100_000, dtype=np.float32,
    )
    char_tfidf = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
        max_features=100_000, dtype=np.float32,
    )
    if name == "M3":
        return char_tfidf
    if name == "M4":
        return FeatureUnion([("word", word_tfidf), ("char", char_tfidf)])
    return word_tfidf


class ClassicPredictor(ClassifierMixin, BaseEstimator):
    def __init__(self, model="M1", seed=42, dimension=100, alpha=1.0, c=1.0):
        self.model = model
        self.seed = seed
        self.dimension = dimension
        self.alpha = alpha
        self.c = c

    def _raw_dense(self, titles):
        parts = POOL[self.model]
        pool_parts = [part for part in parts if part != "format"]
        if not pool_parts:
            return structure_features(titles)
        embeddings = pooled(titles, self.vectors_, self.idf_, pool_parts)
        if "format" in parts:
            matrix = np.concatenate((embeddings, structure_features(titles)), axis=1)
            assert matrix.shape[1] == self.vectors_.vector_size * len(pool_parts) + structure_features([]).shape[1]
            return matrix
        return embeddings

    def fit(self, X, y, vector_bank=None):
        titles = list(X)
        y = binary_labels(y)
        if self.model not in MODELS or not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Expected a registered model and both binary labels")
        if len(titles) != len(y):
            raise ValueError("Title and label counts differ")
        self.classes_ = np.array([0, 1])
        if self.model == "M0":
            self.margin_ = float(np.log(np.sum(y == 1) / np.sum(y == 0)))
            return self
        if self.model in POOL:
            if self.model != "format_only":
                if vector_bank is None:
                    vector_bank = train_vectors(titles, self.seed, self.dimension)
                self.vectors_, self.idf_ = vector_bank
            self.scaler_ = StandardScaler(copy=False)
            train_x = self.scaler_.fit_transform(self._raw_dense(titles))
        else:
            self.vectorizer_ = lexical(self.model)
            train_x = self.vectorizer_.fit_transform(titles)
        if self.model == "M1":
            self.head_ = HandNB(self.alpha).fit(train_x, y)
            reference = MultinomialNB(alpha=self.alpha).fit(train_x, y)
            np.testing.assert_allclose(
                self.head_.feature_log_prob_, reference.feature_log_prob_,
                atol=1e-10, rtol=1e-10,
            )
            np.testing.assert_allclose(self.head_.class_log_prior_, reference.class_log_prior_)
            np.testing.assert_array_equal(self.head_.predict(train_x), reference.predict(train_x))
        elif self.model in ("M2", "M3", "M4"):
            self.head_ = MultinomialNB(alpha=self.alpha).fit(train_x, y)
        else:
            self.head_ = LinearSVC(
                C=self.c, dual="auto", random_state=self.seed, max_iter=5000,
            ).fit(train_x, y)
        return self

    def features(self, X):
        titles = list(X)
        if self.model == "M0":
            return csr_matrix((len(titles), 1), dtype=np.float32)
        if self.model in POOL:
            return self.scaler_.transform(self._raw_dense(titles))
        return self.vectorizer_.transform(titles)

    def predict_scores(self, X):
        return title_margins(list(X), self._nonempty_scores)

    def _nonempty_scores(self, X):
        if self.model == "M0":
            return np.full(len(X), self.margin_)
        matrix = self.features(X)
        if isinstance(self.head_, HandNB):
            joint = self.head_.joint(matrix)
            return joint[:, 1] - joint[:, 0]
        if isinstance(self.head_, MultinomialNB):
            logs = self.head_.predict_log_proba(matrix)
            return logs[:, 1] - logs[:, 0]
        return self.head_.decision_function(matrix)

    decision_function = predict_scores

    def predict(self, X):
        return (self.predict_scores(X) > 0).astype(int)
