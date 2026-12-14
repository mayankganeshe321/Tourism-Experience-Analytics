"""Attraction recommendation engine.

Implements three complementary strategies over the tourism dataset:

* Content-based filtering - cosine similarity over attraction features
  (category, city and TF-IDF of name/address text).
* Collaborative filtering - item-based CF on the centered user-item rating
  matrix (adjusted cosine similarity); also used for rating prediction.
* Hybrid - a weighted blend of collaborative, content and popularity signals.

Only 30 attractions exist in the catalogue, which makes an item-based approach
well suited: each attraction accumulates thousands of ratings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from . import config
from .metrics import average_precision, precision_at_k, recall_at_k, regression_metrics

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "and", "of", "at", "in", "on", "for", "to", "a", "an", "by",
    "jalan", "jl", "no", "indonesia", "kecamatan", "kabupaten", "desa",
}


def _tokenize(text: str) -> list[str]:
    return [
        tok for tok in _TOKEN_RE.findall(str(text).lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    ]


def _text_tfidf(docs: list[str]) -> np.ndarray:
    tokens = [_tokenize(doc) for doc in docs]
    vocab = sorted({tok for doc in tokens for tok in doc})
    index = {tok: i for i, tok in enumerate(vocab)}
    n_docs = len(docs)

    df = np.zeros(len(vocab))
    tf = np.zeros((n_docs, len(vocab)))
    for row, toks in enumerate(tokens):
        counts: dict[str, int] = {}
        for tok in toks:
            counts[tok] = counts.get(tok, 0) + 1
        for tok, count in counts.items():
            tf[row, index[tok]] = count
            df[index[tok]] += 1

    idf = np.log((1 + n_docs) / (1 + df)) + 1.0
    return _l2_normalize(tf * idf)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _one_hot(values: pd.Series) -> np.ndarray:
    codes = pd.Categorical(values).codes
    n = int(codes.max()) + 1 if len(codes) else 0
    out = np.zeros((len(codes), n))
    out[np.arange(len(codes)), codes] = 1.0
    return out


def _zscore(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    std = vec.std()
    if std == 0:
        return np.zeros_like(vec)
    return (vec - vec.mean()) / std


@dataclass
class Recommender:
    items: pd.DataFrame
    item_ids: list
    item_index: dict
    user_index: dict
    rating_matrix: sparse.csr_matrix          # users x items (mean rating per pair)
    item_mean: np.ndarray
    cf_similarity: np.ndarray                 # items x items
    content_similarity: np.ndarray            # items x items
    popularity: np.ndarray
    global_mean: float
    popularity_score: np.ndarray = field(default=None)
    rating_score: np.ndarray = field(default=None)

    # ------------------------------------------------------------------ #
    def _catalog_frame(self, scores: np.ndarray, exclude: set[int], top_n: int) -> pd.DataFrame:
        order = np.argsort(scores)[::-1]
        rows = []
        for idx in order:
            if idx in exclude:
                continue
            rows.append(
                {
                    "AttractionId": int(self.item_ids[idx]),
                    "Attraction": self.items.iloc[idx]["Attraction"],
                    "AttractionType": self.items.iloc[idx]["AttractionType"],
                    "AttractionCity": self.items.iloc[idx]["AttractionCity"],
                    "AttractionCountry": self.items.iloc[idx]["AttractionCountry"],
                    "MeanRating": round(float(self.item_mean[idx]), 3),
                    "Visits": int(self.popularity[idx]),
                    "Score": round(float(scores[idx]), 4),
                }
            )
            if len(rows) >= top_n:
                break
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    def _scores_from_row(self, row: np.ndarray, method: str) -> np.ndarray:
        """Compute catalogue scores from a user rating vector (0 = unrated)."""
        n_items = len(self.item_ids)
        rated = np.nonzero(row)[0]

        centered = np.zeros(n_items)
        centered[rated] = row[rated] - self.item_mean[rated]
        cf = self.cf_similarity @ centered

        weights = np.zeros(n_items)
        weights[rated] = np.clip(row[rated] - 3.0, 0.0, None)
        if weights.sum() == 0 and len(rated):
            weights[rated] = 1.0
        content = self.content_similarity @ weights
        if weights.sum() > 0:
            content = content / weights.sum()

        if method == "collaborative":
            return _zscore(cf)
        if method == "content":
            return _zscore(content) + 0.1 * self.rating_score
        return (
            _zscore(cf)
            + 0.6 * _zscore(content)
            + 0.2 * self.popularity_score
            + 0.1 * self.rating_score
        )

    def _user_row(self, user_id) -> np.ndarray | None:
        if user_id not in self.user_index:
            return None
        return self.rating_matrix[self.user_index[user_id]].toarray().ravel()

    def recommend_for_user(
        self,
        user_id,
        top_n: int = 10,
        method: str = "hybrid",
        exclude_seen: bool = True,
    ) -> pd.DataFrame:
        row = self._user_row(user_id)
        if row is None:
            return self.recommend_for_preferences(method=method, top_n=top_n)

        score = self._scores_from_row(row, method)
        seen = set(np.nonzero(row)[0].tolist()) if exclude_seen else set()
        return self._catalog_frame(score, seen, top_n)

    def recommend_for_preferences(
        self,
        preferred_types: list[str] | None = None,
        preferred_city: str | None = None,
        preferred_region: str | None = None,
        top_n: int = 10,
        method: str = "hybrid",
    ) -> pd.DataFrame:
        n_items = len(self.item_ids)
        preference = np.zeros(n_items)
        types = set(preferred_types or [])
        for idx in range(n_items):
            row = self.items.iloc[idx]
            value = 0.0
            if types and row["AttractionType"] in types:
                value += 1.0
            if preferred_city and row["AttractionCity"] == preferred_city:
                value += 0.5
            if preferred_region and row["AttractionRegion"] == preferred_region:
                value += 0.25
            preference[idx] = value

        content = self.content_similarity @ preference
        if preference.sum() > 0:
            content = content / preference.sum()

        if method == "collaborative" or preference.sum() == 0:
            score = 0.5 * self.popularity_score + 0.5 * self.rating_score
            if preference.sum() > 0:
                score = _zscore(content) + 0.3 * score
        elif method == "content":
            score = _zscore(content) + 0.15 * self.rating_score
        else:
            score = _zscore(content) + 0.35 * self.popularity_score + 0.25 * self.rating_score

        return self._catalog_frame(score, set(), top_n)

    def similar_attractions(self, attraction_id, top_n: int = 10) -> pd.DataFrame:
        idx = self.item_index[attraction_id]
        scores = self.content_similarity[idx].copy()
        scores[idx] = -np.inf
        return self._catalog_frame(scores, {idx}, top_n)

    # ------------------------------------------------------------------ #
    def predict_rating(self, user_id, attraction_id, k_neighbours: int = 10,
                       shrinkage: float = 5.0) -> float:
        """Item-based CF rating prediction.

        Only positively correlated neighbours are used and the deviation is
        shrunk toward the attraction mean when few neighbours are available.
        """
        if attraction_id not in self.item_index:
            return self.global_mean
        target = self.item_index[attraction_id]
        row = self._user_row(user_id)
        if row is None:
            return float(self.item_mean[target])

        rated = np.nonzero(row)[0]
        rated = rated[rated != target]
        if len(rated) == 0:
            return float(self.item_mean[target])

        sims = self.cf_similarity[target, rated]
        keep = sims > 0
        sims, rated = sims[keep], rated[keep]
        if len(sims) == 0:
            return float(self.item_mean[target])
        if k_neighbours:
            keep = np.argsort(np.abs(sims))[::-1][:k_neighbours]
            sims, rated = sims[keep], rated[keep]

        deviations = row[rated] - self.item_mean[rated]
        denom = np.abs(sims).sum()
        if denom == 0:
            return float(self.item_mean[target])
        shrinkage_factor = len(sims) / (len(sims) + shrinkage)
        prediction = self.item_mean[target] + shrinkage_factor * (sims * deviations).sum() / denom
        return float(np.clip(prediction, 1, 5))


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
def build_recommender(master: pd.DataFrame, smoothing: float = 5.0) -> Recommender:
    items = (
        master.groupby("AttractionId")
        .agg(
            Attraction=("Attraction", "first"),
            AttractionType=("AttractionType", "first"),
            AttractionCity=("AttractionCity", "first"),
            AttractionCountry=("AttractionCountry", "first"),
            AttractionRegion=("AttractionRegion", "first"),
            AttractionAddress=("AttractionAddress", "first"),
            Visits=("Rating", "size"),
            MeanRating=("Rating", "mean"),
        )
        .reset_index()
        .sort_values("AttractionId")
        .reset_index(drop=True)
    )
    item_ids = items["AttractionId"].tolist()
    item_index = {attraction_id: i for i, attraction_id in enumerate(item_ids)}

    pairs = master.groupby(["UserId", "AttractionId"], as_index=False)["Rating"].mean()
    user_ids = sorted(pairs["UserId"].unique())
    user_index = {user_id: i for i, user_id in enumerate(user_ids)}

    rows = pairs["UserId"].map(user_index).to_numpy()
    cols = pairs["AttractionId"].map(item_index).to_numpy()
    data = pairs["Rating"].to_numpy(dtype=float)
    rating_matrix = sparse.csr_matrix(
        (data, (rows, cols)), shape=(len(user_ids), len(item_ids))
    )

    global_mean = float(pairs["Rating"].mean())
    sums = np.asarray(rating_matrix.sum(axis=0)).ravel()
    n_ratings = np.asarray((rating_matrix > 0).sum(axis=0)).ravel().astype(float)
    item_mean = (sums + smoothing * global_mean) / (n_ratings + smoothing)

    centered = rating_matrix.tocoo()
    centered_matrix = sparse.csr_matrix(
        (centered.data - item_mean[centered.col], (centered.row, centered.col)),
        shape=rating_matrix.shape,
    )

    item_vectors = centered_matrix.T.tocsr()
    norms = np.sqrt(item_vectors.multiply(item_vectors).sum(axis=1)).A.ravel()
    norms[norms == 0] = 1.0
    item_vectors = sparse.diags(1.0 / norms) @ item_vectors
    cf_similarity = (item_vectors @ item_vectors.T).toarray()
    np.fill_diagonal(cf_similarity, 1.0)

    type_block = _l2_normalize(_one_hot(items["AttractionType"]))
    city_block = _l2_normalize(_one_hot(items["AttractionCity"]))
    text = (
        items["Attraction"].astype(str) + " " + items["AttractionAddress"].astype(str)
    ).tolist()
    text_block = _text_tfidf(text)

    content_features = _l2_normalize(
        np.hstack([type_block * 1.0, city_block * 0.5, text_block * 0.5])
    )
    content_similarity = content_features @ content_features.T

    popularity = n_ratings.astype(int)
    popularity_score = _zscore(np.log1p(popularity))
    rating_score = _zscore(item_mean)

    return Recommender(
        items=items,
        item_ids=item_ids,
        item_index=item_index,
        user_index=user_index,
        rating_matrix=rating_matrix,
        item_mean=item_mean,
        cf_similarity=cf_similarity,
        content_similarity=content_similarity,
        popularity=popularity,
        global_mean=global_mean,
        popularity_score=popularity_score,
        rating_score=rating_score,
    )


# --------------------------------------------------------------------------- #
# Offline evaluation
# --------------------------------------------------------------------------- #
def evaluate_rating_prediction(master: pd.DataFrame, max_test_pairs: int = 20000) -> dict:
    """Hold out 20% of unique user-attraction pairs and predict their ratings."""
    pairs = master.groupby(["UserId", "AttractionId"], as_index=False)["Rating"].mean()
    rng = np.random.default_rng(config.RANDOM_STATE)
    mask = rng.random(len(pairs)) < 0.8
    train_pairs, test_pairs = pairs[mask], pairs[~mask]

    train_master = master.merge(
        train_pairs[["UserId", "AttractionId"]], on=["UserId", "AttractionId"], how="inner"
    )
    model = build_recommender(train_master)

    if len(test_pairs) > max_test_pairs:
        test_pairs = test_pairs.sample(max_test_pairs, random_state=config.RANDOM_STATE)

    y_true = test_pairs["Rating"].to_numpy()
    y_pred = np.array(
        [model.predict_rating(u, a) for u, a in
         zip(test_pairs["UserId"], test_pairs["AttractionId"])]
    )
    metrics = regression_metrics(y_true, y_pred)
    metrics["pairs_evaluated"] = int(len(test_pairs))
    return metrics


def evaluate_ranking(master: pd.DataFrame, k: int = 10, max_users: int = 500) -> dict:
    """Leave-one-liked-item-out ranking evaluation over active users."""
    liked = master[master["Rating"] >= 4]
    user_counts = liked.groupby("UserId").size()
    active_users = user_counts[user_counts >= 5].index.tolist()

    rng = np.random.default_rng(config.RANDOM_STATE)
    if len(active_users) > max_users:
        active_users = list(rng.choice(active_users, size=max_users, replace=False))

    model = build_recommender(master)

    precisions, recalls, aps = [], [], []
    for user_id in active_users:
        if user_id not in model.user_index:
            continue
        user_liked = liked[liked["UserId"] == user_id]["AttractionId"].tolist()
        if len(user_liked) < 2:
            continue
        held_out = user_liked[-1]
        target_idx = model.item_index[held_out]

        row = model.rating_matrix[model.user_index[user_id]].toarray().ravel().copy()
        row[target_idx] = 0.0
        score = model._scores_from_row(row, "hybrid")
        seen = set(np.nonzero(row)[0].tolist())
        recs = model._catalog_frame(score, seen, k)
        rec_ids = recs["AttractionId"].tolist()

        relevant = {held_out}
        precisions.append(precision_at_k(rec_ids, relevant, k))
        recalls.append(recall_at_k(rec_ids, relevant, k))
        aps.append(average_precision(rec_ids, relevant))

    return {
        "users_evaluated": len(precisions),
        "k": k,
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        "MAP": float(np.mean(aps)) if aps else 0.0,
    }


def main() -> None:
    import json

    master = pd.read_parquet(config.MASTER_FILE)
    model = build_recommender(master)

    rating_eval = evaluate_rating_prediction(master)
    ranking_eval = evaluate_ranking(master, k=10)

    results = {
        "catalog_size": len(model.item_ids),
        "users": len(model.user_index),
        "cf_rating_prediction": rating_eval,
        "ranking": ranking_eval,
        "mean_rating_by_attraction": model.items.set_index("Attraction")["MeanRating"]
        .sort_values(ascending=False).round(3).to_dict(),
    }
    with open(config.REPORTS_DIR / "recommendation_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=float)

    print("CF rating prediction:", {k: round(v, 4) for k, v in rating_eval.items()})
    print("Ranking:", {k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in ranking_eval.items()})
    sample_user = list(model.user_index.keys())[0]
    print("\nSample recommendations for a random user:")
    print(model.recommend_for_user(sample_user, top_n=5).to_string(index=False))
    print(f"Saved -> {config.REPORTS_DIR / 'recommendation_metrics.json'}")


if __name__ == "__main__":
    main()
