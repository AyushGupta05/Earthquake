"""Public data preparation for VALIDATION.md. No network or model downloads."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 20261231
HASHES = {
    "flights.csv": "b791a2590c9167aa0bd3cb45af3f64101180878cf088c183eae4011e3a654f42",
    "dblp-acm.zip": "cc06e2881cdde3efdccb399b1357171c07d720b47ee7ebe19b66daf9d7c2aef1",
}
FLIGHT_DESIGNS = ("four_hour", "one_hour", "day", "random_half", "random_eight")
PAPER_DESIGNS = ("authors", "initials")
DESIGNS = FLIGHT_DESIGNS + PAPER_DESIGNS


def rng(*stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, *stream])))


def checked(folder, name):
    path = Path(folder)/name
    if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError("unexpected data digest for "+name)
    return path


@dataclass(frozen=True)
class Tasks:
    """Paired rows held by the evaluator. No ordering is given to a matcher."""
    pred: np.ndarray
    y: np.ndarray
    keys: np.ndarray
    name: str

    def __post_init__(self):
        if (len(self.pred) != len(self.y) or len(self.keys) != len(self.y)
                or self.pred.ndim != 2 or self.y.ndim != 1
                or set(np.unique(self.y)) != {0, 1}):
            raise ValueError("inconsistent evaluation panel")


def _pool(scores, delay=None):
    cut = np.arange(1, 10)/10
    n = len(scores[0])
    if not all(np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)) for p in scores):
        raise ValueError("invalid classifier probabilities")
    preds = [p[:, None] >= cut for p in scores]
    preds.extend([np.zeros((n, 1)), np.ones((n, 1))])
    if delay is not None:
        preds.append(delay[:, None] >= np.arange(0, 31, 5))
    return np.ascontiguousarray(np.column_stack(preds), dtype=float)


def flights(folder):
    cols = ["year", "month", "day", "dep_delay", "arr_delay", "hour", "minute",
            "sched_arr_time", "distance", "origin", "dest", "carrier"]
    df = pd.read_csv(checked(folder, "flights.csv"), usecols=cols)
    assert len(df) == 336776
    df = df[np.isfinite(df.dep_delay) & np.isfinite(df.arr_delay)].copy()
    dt = pd.to_datetime(df[["year", "month", "day"]])
    df["weekday"] = dt.dt.dayofweek
    df["arr_hour"] = df.sched_arr_time//100
    df["arr_minute"] = df.sched_arr_time % 100
    fit = (df.month <= 5).to_numpy()
    target = (df.arr_delay.to_numpy() >= 15).astype(float)
    cat = df[["origin", "dest", "carrier"]]
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat[fit])
    numeric = df[["dep_delay", "hour", "minute", "arr_hour", "arr_minute",
                  "distance", "weekday", "month"]].to_numpy()
    X = np.column_stack((numeric, enc.transform(cat)))
    assert np.isfinite(X).all()
    tree = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, learning_rate=.1,
                                          early_stopping=False, random_state=SEED)
    tree.fit(X[fit], target[fit])
    scaler = StandardScaler().fit(X[fit])
    lr = LogisticRegression(max_iter=2000, C=1, random_state=SEED)
    lr.fit(scaler.transform(X[fit]), target[fit])
    # Only the service uses these keys. No exact date or flight ID goes to the analyst.
    routes = pd.factorize(pd.MultiIndex.from_frame(df[["month", "day", "origin", "dest"]]))[0]
    keys = np.column_stack((routes, df.hour.to_numpy()))
    days = (dt - pd.Timestamp("2013-07-01")).dt.days.to_numpy()

    def task(mask, name):
        x = X[mask]
        p = tree.predict_proba(x)[:, 1], lr.predict_proba(scaler.transform(x))[:, 1]
        return Tasks(_pool(p, x[:, 0]), target[mask], keys[mask], name)

    source = task((df.month == 6).to_numpy(), "June")
    weeks = [task((days >= i*7) & (days < (i+1)*7), f"week{i+1:02d}") for i in range(26)]
    return source, list(zip(weeks[::2], weeks[1::2])), int(fit.sum()), len(df)


def _matched(folder):
    with zipfile.ZipFile(checked(folder, "dblp-acm.zip")) as archive:
        def load(name, fields):
            with archive.open(name+".csv") as stream:
                return pd.read_csv(stream, usecols=fields, encoding="latin1", dtype=str,
                                   keep_default_na=False)
        left = load("tableA", ["id", "authors", "year", "title"])
        right = load("tableB", ["id", "authors", "year", "venue"])
        edges = load("matches", ["idDBLP", "idACM"])
    assert len(edges) == edges.idDBLP.nunique() == edges.idACM.nunique() == 2224
    assert left.id.is_unique and right.id.is_unique
    left = left.set_index("id").loc[edges.idDBLP].reset_index(drop=True)
    right = right.set_index("id").loc[edges.idACM].reset_index(drop=True)
    assert np.array_equal(left.year, right.year)
    return left, right


def papers(folder):
    left, right = _matched(folder)
    year = left.year.to_numpy(int)
    assert set(year) == set(range(1994, 2004))
    y = right.venue.isin(["International Conference on Management of Data",
                          "Very Large Data Bases"]).to_numpy(float)
    fit = year <= 1996
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X = tfidf.fit_transform(left.title[fit])
    models = [LogisticRegression(C=1, max_iter=2000, random_state=SEED), MultinomialNB(alpha=1)]
    for model in models:
        model.fit(X, y[fit])
    fields = np.column_stack((left.authors.to_numpy(), right.authors.to_numpy()))

    def task(yr):
        loc = year == yr
        x = tfidf.transform(left.title[loc])
        scores = [model.predict_proba(x)[:, 1] for model in models]
        return Tasks(_pool(scores), y[loc], fields[loc], str(yr))

    past = [fields[year == yr] for yr in range(1994, 1997)]
    future = [task(yr) for yr in range(1998, 2004)]
    return task(1997), list(zip(future, future[1:])), past, len(y)


def _text(s, reduced):
    parts = re.findall(r"[a-z0-9]+", s.lower())
    return " ".join(p[0] if reduced else p for p in parts)


def similarities(a, b, reduced):
    """No titles, class labels, or original IDs enter this function."""
    names = [_text(s, reduced) for s in list(a) + list(b)]
    from sklearn.feature_extraction.text import CountVectorizer
    features = []
    for params in (dict(analyzer="word", token_pattern=r"(?u)\b\w+\b"),
                   dict(analyzer="char", ngram_range=(3, 3))):
        vec = CountVectorizer(binary=True, **params)
        # A possible all-empty representation receives similarity zero.
        if not any(map(vec.build_analyzer(), names)):
            features.extend([np.zeros((len(a), len(b)))]*3)
            continue
        x = vec.fit_transform(names)
        u, v = x[:len(a)], x[len(a):]
        l, r = u.sum(axis=1).A, v.sum(axis=1).A.T
        common = (u @ v.T).toarray()
        union = l+r-common
        features.extend([common/np.maximum(1, union), common/np.maximum(1, np.minimum(l, r)),
                         ((common > 0) & (common == union)).astype(float)])
    return np.stack(features, axis=2)


def link_model(past, reduced):
    xs = [similarities(g[:, 0], g[:, 1], reduced).reshape(-1, 6) for g in past]
    ys = [np.eye(len(g)).ravel() for g in past]
    lr = LogisticRegression(C=1, class_weight="balanced", max_iter=2000, random_state=SEED)
    return lr.fit(np.vstack(xs), np.concatenate(ys))


class AuthorLinker:
    """Year-specific randomized assignment. Independent list orders break ties."""
    def __init__(self, keys, model, reduced, generator):
        n = len(keys)
        self.rows = generator.permutation(n)
        self.cols = generator.permutation(n)
        x = similarities(keys[self.rows, 0], keys[self.cols, 1], reduced)
        self.score = model.decision_function(x.reshape(-1, 6)).reshape(n, n)
        if not np.isfinite(self.score).all():
            raise ValueError("nonfinite matching scores")

    def match(self, generator=None):
        logits = self.score
        if generator is not None:
            logits = logits + generator.gumbel(size=logits.shape)
        a, b = linear_sum_assignment(logits, maximize=True)
        p = np.empty(len(a), dtype=np.int32)
        p[self.rows[a]] = self.cols[b]
        return p

    def pair(self, generator, n):
        a = np.stack([self.match(generator) for _ in range(n)])
        b = np.stack([self.match(generator) for _ in range(n)])
        return a, b, None


class Blocks:
    """Permute independently within exact-key groups without dense match matrices."""
    def __init__(self, keys, design):
        self.design, self.m = design, len(keys)
        if design.startswith("random"):
            self.groups = None
        else:
            span = {"one_hour": 1, "four_hour": 4, "day": 24}[design]
            # Hours can include midnight encoded as 24. Drop time completely for day.
            rate = keys[:, 0]*100 + (0 if span == 24 else keys[:, 1]//span)
            _, g, size = np.unique(rate, return_inverse=True, return_counts=True)
            idx = np.argsort(g, kind="stable")
            pos = np.r_[0, size.cumsum()[:-1]]
            self.groups = [idx[pos[size == k, None] + np.arange(k)] for k in np.unique(size)]

    def pair(self, generator, n):
        if self.groups is None:
            count = self.m//(16 if self.design == "random_half" else 8)
            indices = np.broadcast_to(np.arange(self.m, dtype=np.int32), (n, self.m))
            p = generator.permuted(indices, axis=1)
            groups = [p[:, count*8:, None], p[:, :count*8].reshape(n, count, 8)]
        else:
            groups = [np.broadcast_to(g, (n, *g.shape)) for g in self.groups]
        left = np.empty((n, self.m), dtype=np.int32)
        right = np.empty_like(left)
        for g in groups:
            for out in (left, right):
                idx = g.reshape(n, -1)
                other = generator.permuted(g, axis=2).reshape(n, -1)
                np.put_along_axis(out, idx, other, axis=1)
        return left, right, groups
