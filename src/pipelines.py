"""Class-based recommendation pipelines with batch precompute.

Every pipeline from the research is a class with the same shape:

* ``fit(orders, items)``            – train the model (uses
  :func:`create_weighted_interaction_matrix` where a matrix is needed);
* ``recommend(key, n_items)``       – rank for one key (a ``product_id``,
  ``user_id``, ``category``, ``(user, category)`` pair, or
  ``(user, category, subcategory)`` triple, depending on the family);
* ``save_model()``                  – pickle the fitted model;
* ``save_recommendations(...)``     – precompute recs for every key and pickle
  them for serving.

Artifacts land under a two-axis layout::

    src/{prod|offline_eval}/{models|recs}/{family}/{model}.pickle

The ``train_share`` constructor argument switches the whole thing between two
worlds:

* ``train_share is None`` → **production**: fit on *all* data, write to
  ``src/prod/...``. This is the model you deploy.
* ``0 < train_share < 1`` → **offline evaluation**: fit only on the first
  ``train_share`` of the time range (a leakage-safe temporal split) and write to
  ``src/offline_eval/...``. The held-out tail is what the notebook scores against.

Naming follows the old function names mechanically: ``rank_subcategories_ltr`` →
family ``subcategories`` (folder), model ``ltr`` (file). See ``FAMILY_MODELS``.
"""
from __future__ import annotations

import os
import pickle
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp


_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_PROJECT_ROOT, "src")

# Sentinel key for "global" models (popularity lists that are the same for everyone).
GLOBAL_KEY = "__global__"

# Business rule: (category, subcategory) pairs excluded from ranking surfaces.
TO_BE_EXCLUDED = {("Промышленные товары", "Пакеты")}


# ===========================================================================
# Data layer (merged from the former src/utils.py)
# ===========================================================================
def read_data(path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Reads data from csv files located at given path.

    Parameters
    ----------
    path : str
        The path where the csv files are located.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        A tuple containing three pandas DataFrames representing the data, users,
        and items csv files, respectively.

    Raises
    ------
    AssertionError
        If any of the csv files are not found at the given path.
    """

    path_data = os.path.join(path, "data/orders.csv")
    path_items = os.path.join(path, "data/items.csv")
    path_users = os.path.join(path, "data/users.csv")

    # logger.info(f"Reading data from csv files {path_data}")
    assert os.path.exists(path_data), f"File {path_data} not found."
    assert os.path.exists(path_items), f"File {path_items} not found."
    assert os.path.exists(path_users), f"File {path_users} not found."

    data = pd.read_csv(path_data)
    data_users = pd.read_csv(path_users)
    data_items = pd.read_csv(path_items)

    # product_id is an opaque hex string, so it cannot index a row directly.
    # item_uid is the stable per-row id used for navigation and lookups; it
    # survives the reset_index() the ranking helpers do, since they all return
    # slices of this frame.
    data_items = data_items.reset_index(drop=True)
    data_items["item_uid"] = data_items.index

    data["order_dt"] = pd.to_datetime(data["order_dt"])
    # data["order_completed_flg"] = np.array(data["order_completed_flg"].values, dtype=np.float32)

    return data, data_users, data_items


def create_weighted_interaction_matrix(
    data: pd.DataFrame,
    alpha: float = 0.01,
    weighting: str = "qty_recency",
    apply_idf: bool = False,
    max_items: int | None = None,
    qty_clip_lower: float | None = 1.0,
    qty_clip_upper: float | None = None,
    dtype=np.float64,
):
    """
    Build a user-item interaction matrix, weighted according to `weighting`.

    This is the single matrix builder shared by every recommendation pipeline
    (ALS, EASE/ELSA, TIFU-KNN). The defaults reproduce the original
    quantity-x-recency signal used for ALS, while the extra knobs let the
    content/collaborative pipelines request the exact signal they need without
    re-implementing the encoding + sparse-assembly boilerplate.

    Weighting schemes (per order line, before aggregation)
    ------------------------------------------------------
    - ``"count"``       : ``1.0`` — implicit binary/count signal (EASE/ELSA).
    - ``"qty_recency"`` : ``clip(sale_qty) * exp(-alpha * days_since_last)`` —
      quantity scaled by recency decay (ALS default; also TIFU with clipping).

    Post-aggregation weighting
    --------------------------
    - ``apply_idf`` multiplies each item column by ``log(n_users / (1 + df_i))``
      where ``df_i`` is the number of distinct users who bought item ``i``
      (TIFU-KNN's inverse-document-frequency term).

    Parameters
    ----------
    data : pd.DataFrame
        Order interactions with columns ``user_id``, ``product_id``,
        ``sale_qty`` and (for recency) ``order_dt``.
    alpha : float, optional
        Recency-decay rate. Default 0.01.
    weighting : {"qty_recency", "count"}, optional
        Per-line weighting scheme (see above). Default ``"qty_recency"``.
    apply_idf : bool, optional
        Apply per-item IDF weighting after aggregation. Default False.
    max_items : int, optional
        If set, keep only the top-``max_items`` products by total ``sale_qty``
        before encoding (long-tail truncation used by ELSA/TIFU).
    qty_clip_lower, qty_clip_upper : float or None, optional
        Bounds for clipping ``sale_qty`` in the ``qty_recency`` scheme. Either
        may be ``None`` to leave that side unbounded. Defaults: lower 1.0
        (ALS treats every purchase as >= 1 unit), upper unbounded.
    dtype : numpy dtype, optional
        Dtype of the resulting sparse matrix. Default ``np.float64``.

    Returns
    -------
    Tuple[pd.DataFrame, sp.csr_matrix]
        The aggregated DataFrame (columns ``user_idx``, ``item_idx``,
        ``target``, plus first ``user_id`` / ``product_id``) carrying the
        user/item encoders and decoders in ``.attrs``, and the corresponding
        ``(n_users x n_items)`` weighted sparse matrix.
    """
    if weighting not in ("qty_recency", "count"):
        raise ValueError(f"Unknown weighting scheme: {weighting!r}")

    data = data.copy()

    # Long-tail truncation: keep only the most-sold products. Done *before*
    # encoding so indices are dense over the retained catalog, and *before*
    # recency so max_date reflects the retained subset (matches ELSA/TIFU).
    if max_items is not None:
        top_products = (
            data.groupby("product_id")["sale_qty"].sum().nlargest(max_items).index
        )
        data = data[data["product_id"].isin(top_products)]

    # Encode the hex user_id/product_id into contiguous matrix indices. The raw
    # id columns keep their own names, so the index lives under a separate one.
    user_encoder = {uid: idx for idx, uid in enumerate(data["user_id"].unique())}
    data["user_idx"] = data["user_id"].map(user_encoder)

    item_encoder = {iid: idx for idx, iid in enumerate(data["product_id"].unique())}
    data["item_idx"] = data["product_id"].map(item_encoder)

    # Per-line target signal
    if weighting == "count":
        data["target"] = 1.0
    else:  # qty_recency
        # Recency weight: more recent orders get higher weight
        if "order_dt" in data.columns:
            data["order_dt"] = pd.to_datetime(data["order_dt"])
            max_date = data["order_dt"].max()
            days_since = (max_date - data["order_dt"]).dt.days
            recency_weight = np.exp(-alpha * days_since)
        else:
            recency_weight = 1.0

        # Convert to float in case of Decimal types from database, then clip.
        sale_qty = pd.to_numeric(data["sale_qty"], errors="coerce").fillna(1.0)
        if qty_clip_lower is not None or qty_clip_upper is not None:
            sale_qty = sale_qty.clip(lower=qty_clip_lower, upper=qty_clip_upper)
        data["target"] = sale_qty.astype(float) * recency_weight

    # Aggregate by (user_idx, item_idx) - sum up multiple purchases
    agg_data = data.groupby(["user_idx", "item_idx"], as_index=False).agg({
        "target": "sum",
        "user_id": "first",
        "product_id": "first",
    })

    n_users = data["user_idx"].nunique()
    n_items = data["item_idx"].nunique()

    # IDF: down-weight items bought by many users. Each agg_data row is one
    # distinct (user, item) pair, so rows-per-item == distinct buyers of item.
    if apply_idf:
        doc_freq = agg_data.groupby("item_idx")["user_idx"].size()
        idf = np.log(n_users / (1.0 + doc_freq))
        agg_data["target"] = agg_data["target"] * agg_data["item_idx"].map(idf)

    interactions_sparse = sp.csr_matrix(
        (
            agg_data["target"].astype(dtype),
            (agg_data["user_idx"].astype(int), agg_data["item_idx"].astype(int)),
        ),
        shape=(n_users, n_items),
        dtype=dtype,
    )

    # Store encoders in data for later use
    agg_data.attrs["user_encoder"] = user_encoder
    agg_data.attrs["item_encoder"] = item_encoder
    agg_data.attrs["user_decoder"] = {v: k for k, v in user_encoder.items()}
    agg_data.attrs["item_decoder"] = {v: k for k, v in item_encoder.items()}

    return agg_data, interactions_sparse


def _standardize(x: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-spread rescale, so two score vectors can be added fairly."""
    x = np.asarray(x, dtype=np.float64)
    spread = x.std()
    return (x - x.mean()) / spread if spread > 0 else np.zeros_like(x)


def _subcat_product_ids(items: pd.DataFrame) -> dict:
    """
        returns a dict mapping each (category_name, subcategory_name) tuple → list of product_ids in that subcategory.
        {
            ("Electronics", "Phones"):  [101, 102, 103],
            ("Electronics", "Laptops"): [201, 202],
            ("Grocery",     "Dairy"):   [301, 302, 303],
            ...
        }
    """
    meta = items[["product_id", "category_name", "subcategory_name"]].drop_duplicates("product_id")
    return {key: g["product_id"].tolist() for key, g in meta.groupby(["category_name", "subcategory_name"])}


def _drop_cat_subcat_pair_business_rule(merged: pd.DataFrame) -> pd.DataFrame:
    """Drop rows matching any business-rule-excluded (category, subcategory) pair."""
    if not TO_BE_EXCLUDED:
        return merged
    excluded = pd.Series(False, index=merged.index)
    for cat, sub in TO_BE_EXCLUDED:
        excluded |= (merged["category_name"] == cat) & (merged["subcategory_name"] == sub)
    return merged[~excluded]


def _tifu_scores(uv, raw, personal, user_idx: int, n_neighbors: int, repeat_weight: float) -> np.ndarray:
    """User-based TIFU-KNN item scores for one user (shared by infinite & products).

    Neighbour votes (cosine-weighted sum of what the K nearest users bought)
    blended with the user's own time-decayed buy rate when ``repeat_weight > 0``.
    """
    me = uv[user_idx]
    similarity = np.asarray(uv.dot(me.T).toarray()).flatten()
    similarity[user_idx] = -1.0
    # Top-k neighbours via argpartition (O(n)) instead of a full argsort
    # (O(n log n)); the neighbour set is summed, so their internal order is moot.
    k = max(1, min(n_neighbors, similarity.shape[0] - 1))
    neighbors = np.argpartition(similarity, -k)[-k:]
    neighbor_sim = similarity[neighbors].astype(np.float32)
    scores = np.asarray(raw[neighbors].T.dot(neighbor_sim)).flatten()
    if repeat_weight <= 0.0:
        scores[raw[user_idx].nonzero()[1]] = 0.0
        return scores
    own_buy_rate = np.asarray(personal[user_idx].todense()).flatten()
    return _standardize(scores) + repeat_weight * _standardize(own_buy_rate)


def precompute_tifu_pair(inf_tifu, prod_tifu, orders, items, max_keys=None):
    """Compute each user's TIFU-KNN score vector ONCE and emit both surfaces —
    the infinite feed (global top-N) and products-in-subcategory (per-subcat
    slice). The two models produce identical per-user scores (same backbone,
    ``n_neighbors`` and ``repeat_weight``), so scoring them separately would
    duplicate the most expensive step in the whole build.

    Writes both recs pickles and returns ``(n_infinite_keys, n_products_keys)``.
    """
    from collections import defaultdict

    uv, raw, personal = inf_tifu._uv, inf_tifu._raw, inf_tifu._personal
    uenc, pids, p2i = inf_tifu._uenc, inf_tifu._pids, inf_tifu._p2i
    nn, rw = inf_tifu.n_neighbors, inf_tifu.repeat_weight
    n_inf, n_prod = inf_tifu.store_n, prod_tifu.store_n
    sub_pids = prod_tifu._sub_pids

    inf_users = list(uenc)
    if max_keys is not None and len(inf_users) > max_keys:
        inf_users = inf_users[:max_keys]
    prod_keys = prod_tifu.all_keys(orders, items)
    if max_keys is not None and len(prod_keys) > max_keys:
        prod_keys = prod_keys[:max_keys]
    by_user = defaultdict(list)
    for user_id, cat, sub in prod_keys:
        by_user[user_id].append((cat, sub))

    inf_set = set(inf_users)
    inf_recs, prod_recs = {}, {}
    for user_id in inf_set | set(by_user):
        ui = uenc[user_id]
        scores = _tifu_scores(uv, raw, personal, ui, nn, rw)   # the expensive step, once
        if user_id in inf_set:
            k = max(1, min(n_inf, scores.shape[0]))
            top = np.argpartition(scores, -k)[-k:]
            top = top[np.argsort(scores[top])[::-1]]
            inf_recs[user_id] = [pids[i] for i in top]
        for cat, sub in by_user.get(user_id, ()):
            scored = [(scores[p2i[p]], p) for p in sub_pids.get((cat, sub), []) if p in p2i]
            if scored:
                scored.sort(reverse=True)
                prod_recs[(user_id, cat, sub)] = [p for _, p in scored[:n_prod]]

    with open(inf_tifu.recs_path(), "wb") as f:
        pickle.dump(inf_recs, f)
    with open(prod_tifu.recs_path(), "wb") as f:
        pickle.dump(prod_recs, f)
    return len(inf_recs), len(prod_recs)


# ===========================================================================
# Base class
# ===========================================================================
class BaseRecommender:
    """Shared paths, temporal split, and persistence for every pipeline."""

    family: str = ""      # folder: similar / infinite / categories / subcategories / products
    model: str = ""       # file:   popular / ease / tifu_knn / als / ltr
    is_global: bool = False   # True -> single GLOBAL_KEY, recommend ignores the key
    store_n: int = 50         # how many recs to precompute per key

    def __init__(self, train_share: float | None = None, root: str | None = None):
        if train_share is not None and not (0.0 < train_share < 1.0):
            raise ValueError("train_share must be in (0, 1) or None")
        self.train_share = train_share
        self.mode = "offline_eval" if train_share else "prod"
        self.root = root or _SRC
        self.cutoff_ = None

    # ---- paths ----
    def _dir(self, kind: str) -> str:
        d = os.path.join(self.root, self.mode, kind, self.family)
        os.makedirs(d, exist_ok=True)
        return d

    def model_path(self) -> str:
        return os.path.join(self._dir("models"), f"{self.model}.pickle")

    def recs_path(self) -> str:
        return os.path.join(self._dir("recs"), f"{self.model}.pickle")

    # ---- temporal split ----
    def _fit_frame(self, orders: pd.DataFrame) -> pd.DataFrame:
        """Return the slice to train on: the first ``train_share`` of time, or all of it."""
        if not self.train_share:
            return orders
        dt = pd.to_datetime(orders["order_dt"])
        t0, t1 = dt.min(), dt.max()
        self.cutoff_ = t0 + (t1 - t0) * self.train_share
        return orders[dt <= self.cutoff_]

    # ---- to implement in subclasses ----
    def fit(self, orders: pd.DataFrame, items: pd.DataFrame, backbone=None) -> "BaseRecommender":
        raise NotImplementedError

    def recommend(self, key, n_items: int | None = None) -> list:
        raise NotImplementedError

    def all_keys(self, orders: pd.DataFrame, items: pd.DataFrame) -> list:
        raise NotImplementedError

    # ---- persistence ----
    def save_model(self) -> str:
        """Pickle the fitted pipeline (usable directly for ``recommend``)."""
        path = self.model_path()
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    def save_recommendations(self, orders, items, n_items: int | None = None, max_keys: int | None = None):
        """Precompute recs for every key and pickle ``{key: [ids]}`` for serving.

        ``max_keys`` caps the number of keys (a safety valve for the very large
        user×subcategory triple space); leave it ``None`` to precompute all.
        """
        n = n_items or self.store_n
        keys = self.all_keys(orders, items)
        if max_keys is not None and len(keys) > max_keys:
            keys = keys[:max_keys]
        recs = {}
        for k in keys:
            r = self.recommend(k, n)
            if r:
                recs[k] = list(r)
        path = self.recs_path()
        with open(path, "wb") as f:
            pickle.dump(recs, f)
        return path, len(recs)


# ===========================================================================
# similar_items  (key = product_id → list[product_id])
# ===========================================================================
class SimilarPopular(BaseRecommender):
    family, model = "similar", "popular"

    def fit(self, orders, items, backbone=None):
        o = self._fit_frame(orders)
        self._sub_of = items.set_index("product_id")["subcategory_name"].to_dict()
        sales = (
            o.groupby("product_id")["sale_qty"].sum().reset_index(name="q")
            .merge(items[["product_id", "subcategory_name"]], on="product_id", how="inner")
        )
        self._rank = {
            sc: g.sort_values("q", ascending=False)["product_id"].tolist()
            for sc, g in sales.groupby("subcategory_name")
        }
        return self

    def recommend(self, product_id, n_items=None):
        n = n_items or self.store_n
        sub = self._sub_of.get(product_id)
        if sub is None:
            return []
        return [p for p in self._rank.get(sub, []) if p != product_id][:n]

    def all_keys(self, orders, items):
        return items["product_id"].tolist()


class SimilarEase(BaseRecommender):
    family, model = "similar", "ease"

    def __init__(self, train_share=None, root=None, lambda_=500.0, max_items=5000):
        super().__init__(train_share, root)
        self.lambda_ = lambda_
        self.max_items = max_items

    def fit(self, orders, items, backbone=None):
        o = self._fit_frame(orders)
        agg, X = create_weighted_interaction_matrix(
            o, weighting="count", max_items=self.max_items, dtype=np.float32
        )
        p2i = agg.attrs["item_encoder"]
        i2p = agg.attrs["item_decoder"]
        n = len(p2i)
        G = (X.T @ X).toarray().astype(np.float32)
        G += self.lambda_ * np.eye(n, dtype=np.float32)
        P = np.linalg.inv(G)
        B = np.eye(n, dtype=np.float32) - P / np.diag(P)
        np.fill_diagonal(B, 0.0)
        self._B = B
        self._pids = [i2p[i] for i in range(n)]
        self._p2i = p2i
        return self

    def recommend(self, product_id, n_items=None):
        n = n_items or self.store_n
        si = self._p2i.get(product_id)
        if si is None:
            return []
        best_first = np.argsort(self._B[si])[::-1]
        return [self._pids[i] for i in best_first if self._pids[i] != product_id][:n]

    def all_keys(self, orders, items):
        return list(self._p2i)


# ===========================================================================
# infinite_items  (key = user_id → list[product_id])
# ===========================================================================
class InfinitePopular(BaseRecommender):
    family, model, is_global = "infinite", "popular", True

    def fit(self, orders, items, backbone=None):
        o = self._fit_frame(orders)
        self._top = o.groupby("product_id")["sale_qty"].sum().sort_values(ascending=False).index.tolist()
        return self

    def recommend(self, key=None, n_items=None):
        n = n_items or self.store_n
        return self._top[:n]

    def all_keys(self, orders, items):
        return [GLOBAL_KEY]


class InfiniteAls(BaseRecommender):
    family, model = "infinite", "als"

    def __init__(self, train_share=None, root=None, factors=20, regularization=0.1,
                 iterations=15, random_state=42, repeat_weight=1.0):
        super().__init__(train_share, root)
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.random_state = random_state
        self.repeat_weight = repeat_weight

    def fit(self, orders, items, backbone=None):
        if backbone is None:
            from implicit.als import AlternatingLeastSquares
            o = self._fit_frame(orders)
            agg, mat = create_weighted_interaction_matrix(o)
            m = AlternatingLeastSquares(
                factors=self.factors, regularization=self.regularization,
                iterations=self.iterations, random_state=self.random_state,
            )
            m.fit(mat, show_progress=False)
            backbone = {"model": m, "mat": mat, "uenc": agg.attrs["user_encoder"],
                        "ienc": agg.attrs["item_encoder"], "idec": agg.attrs["item_decoder"]}
        self.backbone_ = backbone
        self._model = backbone["model"]
        self._mat = backbone["mat"]
        self._uenc = backbone["uenc"]
        self._idec = backbone["idec"]
        return self

    def recommend(self, user_id, n_items=None):
        n = n_items or self.store_n
        ui = self._uenc.get(user_id)
        if ui is None:
            return []
        als = self._model.item_factors @ self._model.user_factors[ui]
        own = np.asarray(self._mat[ui].todense()).flatten()
        final = _standardize(als) + self.repeat_weight * _standardize(own)
        best_first = np.argsort(final)[::-1][:n]
        return [self._idec[i] for i in best_first if i in self._idec]

    def all_keys(self, orders, items):
        return list(self._uenc)


class InfiniteTifuKnn(BaseRecommender):
    family, model = "infinite", "tifu_knn"

    def __init__(self, train_share=None, root=None, alpha=0.003, max_items=100000,
                 n_neighbors=50, repeat_weight=8.0):
        super().__init__(train_share, root)
        self.alpha = alpha
        self.max_items = max_items
        self.n_neighbors = n_neighbors
        self.repeat_weight = repeat_weight

    def fit(self, orders, items, backbone=None):
        if backbone is None:
            o = self._fit_frame(orders)
            kw = dict(alpha=self.alpha, weighting="qty_recency", qty_clip_lower=None,
                      qty_clip_upper=20, max_items=self.max_items, dtype=np.float32)
            agg, X = create_weighted_interaction_matrix(o, apply_idf=True, **kw)
            _, Xp = create_weighted_interaction_matrix(o, apply_idf=False, **kw)
            row_norms = np.sqrt(np.asarray(X.power(2).sum(axis=1))).flatten()
            row_norms[row_norms == 0] = 1.0
            uv = X.multiply(1.0 / row_norms[:, None]).tocsr()
            p2i = agg.attrs["item_encoder"]
            i2p = agg.attrs["item_decoder"]
            backbone = {"uv": uv, "raw": X, "personal": Xp, "uenc": agg.attrs["user_encoder"],
                        "pids": [i2p[i] for i in range(len(p2i))], "p2i": p2i}
        bb = backbone
        self.backbone_ = bb
        self._uv = bb["uv"]
        self._raw = bb["raw"]
        self._personal = bb["personal"]
        self._uenc = bb["uenc"]
        self._pids = bb["pids"]
        self._p2i = bb["p2i"]
        return self

    def recommend(self, user_id, n_items=None):
        n = n_items or self.store_n
        ui = self._uenc.get(user_id)
        if ui is None:
            return []
        scores = _tifu_scores(self._uv, self._raw, self._personal, ui, self.n_neighbors, self.repeat_weight)
        best_first = np.argsort(scores)[::-1][:n]
        return [self._pids[i] for i in best_first]

    def all_keys(self, orders, items):
        return list(self._uenc)


# ===========================================================================
# categories  (ltr key = user_id → list[category]; popular = global)
# ===========================================================================
class CategoriesPopular(BaseRecommender):
    family, model, is_global = "categories", "popular", True

    def fit(self, orders, items, backbone=None):
        o = self._fit_frame(orders)
        meta = items[["product_id", "category_name", "subcategory_name"]].drop_duplicates("product_id")
        merged = _drop_cat_subcat_pair_business_rule(o.merge(meta, on="product_id", how="inner"))
        self._rank = merged.groupby("category_name")["sale_qty"].sum().sort_values(ascending=False).index.tolist()
        return self

    def recommend(self, key=None, n_items=None):
        return self._rank[: (n_items or self.store_n)]

    def all_keys(self, orders, items):
        return [GLOBAL_KEY]


class CategoriesHeuristicRanker(BaseRecommender):
    family, model = "categories", "heuristic"

    def fit(self, orders, items, backbone=None):
        o = self._fit_frame(orders)
        # user×category and global-category purchase stats in one pass
        comp = o.copy()
        comp["order_dt"] = pd.to_datetime(comp["order_dt"])
        spend_col = "sale_amt" if "sale_amt" in comp.columns else "sale_qty"
        comp["_spend"] = pd.to_numeric(comp[spend_col], errors="coerce").fillna(0.0)
        meta = items[["product_id", "category_name", "subcategory_name"]].drop_duplicates("product_id")
        merged = comp.merge(meta, on="product_id", how="inner")
        now = merged["order_dt"].max()  # recency anchor: read before the business filter
        merged = _drop_cat_subcat_pair_business_rule(merged)
        self._cat_global = (
            merged.groupby("category_name")
            .agg(global_buy_cnt=("sale_qty", "sum"), n_users=("user_id", "nunique"))
            .reset_index()
        )
        u_cat = (
            merged.groupby(["user_id", "category_name"])
            .agg(user_buy_cnt=("sale_qty", "sum"), user_spend=("_spend", "sum"), last_dt=("order_dt", "max"))
            .reset_index()
        )
        u_cat["recency_days"] = (now - u_cat["last_dt"]).dt.days.astype(float)
        u_cat = u_cat.drop(columns=["last_dt"])
        # Index by user_id so a single-user lookup is O(1), not a full-frame scan.
        self._u_cat = u_cat.set_index("user_id").sort_index()
        return self

    def recommend(self, user_id, n_items=None):
        n = n_items or self.store_n
        cols = ["category_name", "user_buy_cnt", "user_spend", "recency_days"]
        try:
            ur = self._u_cat.loc[[user_id], cols]
        except KeyError:
            ur = self._u_cat.iloc[0:0][cols]
        feat = self._cat_global.merge(ur, on="category_name", how="left")
        # featurize: fill user signal, derive ratio and log-scaled popularity
        feat[["user_buy_cnt", "user_spend"]] = feat[["user_buy_cnt", "user_spend"]].fillna(0.0)
        feat["recency_days"] = feat["recency_days"].fillna(9999.0)
        feat["user_cat_ratio"] = feat["user_buy_cnt"] / (feat["user_buy_cnt"].sum() or 1.0)
        feat["log_global_buy_cnt"] = np.log1p(feat["global_buy_cnt"])
        feat["log_n_users"] = np.log1p(feat["n_users"])
        # heuristic score
        feat["score"] = (
            feat["user_buy_cnt"] * 5.0
            + feat["user_spend"] * 0.01
            - feat["recency_days"] * 0.05
            + np.log1p(feat["global_buy_cnt"])
        )
        return feat.sort_values("score", ascending=False)["category_name"].tolist()[:n]

    def all_keys(self, orders, items):
        return self._u_cat.index.unique().tolist()

    def save_recommendations(self, orders, items, n_items=None, max_keys=None):
        """Vectorized batch: score every (user, category) at once instead of one
        full-frame scan per user. Every user is ranked over all categories (user
        signal filled 0 where absent), matching ``recommend`` exactly."""
        n = n_items or self.store_n
        users = self._u_cat.index.unique()
        if max_keys is not None and len(users) > max_keys:
            users = users[:max_keys]

        users_df = pd.DataFrame({"user_id": np.asarray(users)})
        base = users_df.assign(_k=1).merge(self._cat_global.assign(_k=1), on="_k").drop(columns="_k")
        feat = base.merge(self._u_cat.reset_index(), on=["user_id", "category_name"], how="left")
        feat[["user_buy_cnt", "user_spend"]] = feat[["user_buy_cnt", "user_spend"]].fillna(0.0)
        feat["recency_days"] = feat["recency_days"].fillna(9999.0)
        grp = feat.groupby("user_id")["user_buy_cnt"].transform("sum")
        feat["user_cat_ratio"] = feat["user_buy_cnt"] / grp.where(grp > 0, 1.0)
        feat["log_global_buy_cnt"] = np.log1p(feat["global_buy_cnt"])
        feat["log_n_users"] = np.log1p(feat["n_users"])
        feat["score"] = (
            feat["user_buy_cnt"] * 5.0
            + feat["user_spend"] * 0.01
            - feat["recency_days"] * 0.05
            + np.log1p(feat["global_buy_cnt"])
        )
        feat = feat.sort_values(["user_id", "score"], ascending=[True, False])
        top = feat.groupby("user_id", sort=False).head(n)

        recs: dict = {}
        for u, c in top[["user_id", "category_name"]].itertuples(index=False, name=None):
            recs.setdefault(u, []).append(c)
        path = self.recs_path()
        with open(path, "wb") as f:
            pickle.dump(recs, f)
        return path, len(recs)


class CategoriesLtr(CategoriesHeuristicRanker):
    """Real Learning-to-Rank over categories with a CatBoostRanker (YetiRank).

    Serving features are the parent heuristic's (built over the whole fit window);
    the model is trained on a temporal holdout inside that window — features from
    the earlier part, graded relevance (held-out category buy count) from the
    later part, one query group per user. If catboost is missing or the training
    data is degenerate, ``self._model`` stays ``None`` and every method falls
    back to the inherited heuristic ranker.
    """
    family, model = "categories", "ltr"

    FEATURES = ["user_buy_cnt", "user_spend", "recency_days",
                "global_buy_cnt", "n_users", "log_global_buy_cnt"]

    def __init__(self, train_share=None, root=None, loss_function="YetiRank",
                 iterations=300, learning_rate=0.05, depth=6, random_state=42,
                 label_share=0.25):
        super().__init__(train_share, root)
        self.loss_function = loss_function
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.random_state = random_state
        self.label_share = label_share   # trailing time fraction used for labels
        self._model = None

    def fit(self, orders, items, backbone=None):
        super().fit(orders, items)          # serving features (_cat_global, _u_cat) + heuristic fallback
        self._model = None
        try:
            from catboost import CatBoostRanker, Pool
        except ImportError:
            return self
        o = self._fit_frame(orders)
        comp = o.copy()
        comp["order_dt"] = pd.to_datetime(comp["order_dt"])
        spend_col = "sale_amt" if "sale_amt" in comp.columns else "sale_qty"
        comp["_spend"] = pd.to_numeric(comp[spend_col], errors="coerce").fillna(0.0)
        meta = items[["product_id", "category_name", "subcategory_name"]].drop_duplicates("product_id")
        merged = _drop_cat_subcat_pair_business_rule(comp.merge(meta, on="product_id", how="inner"))
        t0, t1 = merged["order_dt"].min(), merged["order_dt"].max()
        cut = t0 + (t1 - t0) * (1.0 - self.label_share)
        feat_part, label_part = merged[merged["order_dt"] <= cut], merged[merged["order_dt"] > cut]
        if label_part.empty:
            return self
        fnow = feat_part["order_dt"].max()
        g_feat = (feat_part.groupby("category_name")
                  .agg(global_buy_cnt=("sale_qty", "sum"), n_users=("user_id", "nunique")).reset_index())
        u_feat = (feat_part.groupby(["user_id", "category_name"])
                  .agg(user_buy_cnt=("sale_qty", "sum"), user_spend=("_spend", "sum"),
                       last_dt=("order_dt", "max")).reset_index())
        u_feat["recency_days"] = (fnow - u_feat["last_dt"]).dt.days.astype(float)
        u_feat = u_feat.drop(columns=["last_dt"])
        rel = (label_part.groupby(["user_id", "category_name"])["sale_qty"].sum()
               .reset_index(name="relevance"))
        # documents per user (query) = categories seen in either window
        cand = pd.concat([u_feat[["user_id", "category_name"]],
                          rel[["user_id", "category_name"]]]).drop_duplicates()
        train = (cand.merge(u_feat, on=["user_id", "category_name"], how="left")
                     .merge(g_feat, on="category_name", how="left")
                     .merge(rel, on=["user_id", "category_name"], how="left"))
        train["relevance"] = train["relevance"].fillna(0.0).clip(lower=0.0)
        train[["user_buy_cnt", "user_spend"]] = train[["user_buy_cnt", "user_spend"]].fillna(0.0)
        train["recency_days"] = train["recency_days"].fillna(9999.0)
        train[["global_buy_cnt", "n_users"]] = train[["global_buy_cnt", "n_users"]].fillna(0.0)
        train["log_global_buy_cnt"] = np.log1p(train["global_buy_cnt"])
        # keep only informative groups: >= 2 documents and at least one positive
        g = train.groupby("user_id")["relevance"]
        train = train[(g.transform("size") >= 2) & (g.transform("max") > 0)]
        if train.empty:
            return self
        train = train.sort_values("user_id")   # CatBoost needs contiguous groups
        model = CatBoostRanker(
            loss_function=self.loss_function, iterations=self.iterations,
            learning_rate=self.learning_rate, depth=self.depth,
            random_seed=self.random_state, verbose=False,
        )
        model.fit(Pool(data=train[self.FEATURES], label=train["relevance"].to_numpy(),
                       group_id=train["user_id"].astype(str).to_numpy()))
        self._model = model
        return self

    def recommend(self, user_id, n_items=None):
        n = n_items or self.store_n
        if self._model is None:
            return super().recommend(user_id, n)
        cols = ["category_name", "user_buy_cnt", "user_spend", "recency_days"]
        try:
            ur = self._u_cat.loc[[user_id], cols]
        except KeyError:
            return super().recommend(user_id, n)   # cold-start user -> heuristic
        feat = self._cat_global.merge(ur, on="category_name", how="left")
        feat[["user_buy_cnt", "user_spend"]] = feat[["user_buy_cnt", "user_spend"]].fillna(0.0)
        feat["recency_days"] = feat["recency_days"].fillna(9999.0)
        feat[["global_buy_cnt", "n_users"]] = feat[["global_buy_cnt", "n_users"]].fillna(0.0)
        feat["log_global_buy_cnt"] = np.log1p(feat["global_buy_cnt"])
        feat["score"] = self._model.predict(feat[self.FEATURES])
        return feat.sort_values("score", ascending=False)["category_name"].tolist()[:n]

    def save_recommendations(self, orders, items, n_items=None, max_keys=None):
        if self._model is None:
            return super().save_recommendations(orders, items, n_items, max_keys)
        n = n_items or self.store_n
        users = self._u_cat.index.unique()
        if max_keys is not None and len(users) > max_keys:
            users = users[:max_keys]
        users_df = pd.DataFrame({"user_id": np.asarray(users)})
        base = users_df.assign(_k=1).merge(self._cat_global.assign(_k=1), on="_k").drop(columns="_k")
        feat = base.merge(self._u_cat.reset_index(), on=["user_id", "category_name"], how="left")
        feat[["user_buy_cnt", "user_spend"]] = feat[["user_buy_cnt", "user_spend"]].fillna(0.0)
        feat["recency_days"] = feat["recency_days"].fillna(9999.0)
        feat[["global_buy_cnt", "n_users"]] = feat[["global_buy_cnt", "n_users"]].fillna(0.0)
        feat["log_global_buy_cnt"] = np.log1p(feat["global_buy_cnt"])
        feat["score"] = self._model.predict(feat[self.FEATURES])
        feat = feat.sort_values(["user_id", "score"], ascending=[True, False])
        top = feat.groupby("user_id", sort=False).head(n)
        recs: dict = {}
        for u, c in top[["user_id", "category_name"]].itertuples(index=False, name=None):
            recs.setdefault(u, []).append(c)
        path = self.recs_path()
        with open(path, "wb") as f:
            pickle.dump(recs, f)
        return path, len(recs)


# ===========================================================================
# subcategories  (ltr key = (user, category) → list[subcategory]; popular key = category)
# ===========================================================================
class SubcategoriesPopular(BaseRecommender):
    family, model = "subcategories", "popular"

    def fit(self, orders, items, backbone=None):
        o = self._fit_frame(orders)
        meta = items[["product_id", "category_name", "subcategory_name"]].drop_duplicates("product_id")
        merged = _drop_cat_subcat_pair_business_rule(o.merge(meta, on="product_id", how="inner"))
        sub_vol = (
            merged.groupby(["category_name", "subcategory_name"])["sale_qty"].sum()
            .reset_index().sort_values("sale_qty", ascending=False)
        )
        self._rank = {c: g["subcategory_name"].tolist() for c, g in sub_vol.groupby("category_name")}
        return self

    def recommend(self, category_name, n_items=None):
        return self._rank.get(category_name, [])[: (n_items or self.store_n)]

    def all_keys(self, orders, items):
        return list(self._rank)


class SubcategoriesHeuristicRanker(BaseRecommender):
    family, model = "subcategories", "heuristic"

    def fit(self, orders, items, backbone=None):
        o = self._fit_frame(orders)
        # user×subcategory and global-subcategory purchase stats in one pass
        comp = o.copy()
        comp["order_dt"] = pd.to_datetime(comp["order_dt"])
        spend_col = "sale_amt" if "sale_amt" in comp.columns else "sale_qty"
        comp["_spend"] = pd.to_numeric(comp[spend_col], errors="coerce").fillna(0.0)
        meta = items[["product_id", "category_name", "subcategory_name"]].drop_duplicates("product_id")
        merged = comp.merge(meta, on="product_id", how="inner")
        now = merged["order_dt"].max()  # recency anchor: read before the business filter
        merged = _drop_cat_subcat_pair_business_rule(merged)
        self._sub_global = (
            merged.groupby(["category_name", "subcategory_name"])
            .agg(global_buy_cnt=("sale_qty", "sum"), n_users=("user_id", "nunique"))
            .reset_index()
        )
        u_sub = (
            merged.groupby(["user_id", "category_name", "subcategory_name"])
            .agg(user_buy_cnt=("sale_qty", "sum"), user_spend=("_spend", "sum"), last_dt=("order_dt", "max"))
            .reset_index()
        )
        u_sub["recency_days"] = (now - u_sub["last_dt"]).dt.days.astype(float)
        u_sub = u_sub.drop(columns=["last_dt"])
        # Index by (user, category) so a single lookup is O(1), not a full-frame scan.
        self._u_sub = u_sub.set_index(["user_id", "category_name"]).sort_index()
        return self

    def recommend(self, key, n_items=None):
        n = n_items or self.store_n
        user_id, category_name = key
        global_sub = self._sub_global[self._sub_global["category_name"] == category_name]
        if global_sub.empty:
            return []
        cols = ["subcategory_name", "user_buy_cnt", "user_spend", "recency_days"]
        try:
            ur = self._u_sub.loc[[(user_id, category_name)], cols]
        except KeyError:
            ur = self._u_sub.iloc[0:0][cols]
        feat = global_sub.merge(ur, on="subcategory_name", how="left")
        # featurize: fill user signal, derive ratio and log-scaled popularity
        feat[["user_buy_cnt", "user_spend"]] = feat[["user_buy_cnt", "user_spend"]].fillna(0.0)
        feat["recency_days"] = feat["recency_days"].fillna(9999.0)
        feat["user_cat_ratio"] = feat["user_buy_cnt"] / (feat["user_buy_cnt"].sum() or 1.0)
        feat["log_global_buy_cnt"] = np.log1p(feat["global_buy_cnt"])
        feat["log_n_users"] = np.log1p(feat["n_users"])
        # heuristic score
        feat["score"] = (
            feat["user_buy_cnt"] * 5.0
            + feat["user_spend"] * 0.01
            - feat["recency_days"] * 0.05
            + np.log1p(feat["global_buy_cnt"])
        )
        return feat.sort_values("score", ascending=False)["subcategory_name"].tolist()[:n]

    def all_keys(self, orders, items):
        return list(map(tuple, self._u_sub.index.unique().tolist()))

    def save_recommendations(self, orders, items, n_items=None, max_keys=None):
        """Vectorized batch: expand every observed (user, category) to its
        subcategories and score them all at once, instead of a full-frame scan
        per pair. Matches ``recommend`` exactly (per-(user,category) ratio)."""
        n = n_items or self.store_n
        pairs = self._u_sub.index.unique()
        if max_keys is not None and len(pairs) > max_keys:
            pairs = pairs[:max_keys]

        pairs_df = pd.DataFrame(list(pairs), columns=["user_id", "category_name"])
        base = pairs_df.merge(self._sub_global, on="category_name", how="inner")
        feat = base.merge(self._u_sub.reset_index(),
                          on=["user_id", "category_name", "subcategory_name"], how="left")
        feat[["user_buy_cnt", "user_spend"]] = feat[["user_buy_cnt", "user_spend"]].fillna(0.0)
        feat["recency_days"] = feat["recency_days"].fillna(9999.0)
        grp = feat.groupby(["user_id", "category_name"])["user_buy_cnt"].transform("sum")
        feat["user_cat_ratio"] = feat["user_buy_cnt"] / grp.where(grp > 0, 1.0)
        feat["log_global_buy_cnt"] = np.log1p(feat["global_buy_cnt"])
        feat["log_n_users"] = np.log1p(feat["n_users"])
        feat["score"] = (
            feat["user_buy_cnt"] * 5.0
            + feat["user_spend"] * 0.01
            - feat["recency_days"] * 0.05
            + np.log1p(feat["global_buy_cnt"])
        )
        feat = feat.sort_values(["user_id", "category_name", "score"], ascending=[True, True, False])
        top = feat.groupby(["user_id", "category_name"], sort=False).head(n)

        recs: dict = {}
        for u, c, s in top[["user_id", "category_name", "subcategory_name"]].itertuples(index=False, name=None):
            recs.setdefault((u, c), []).append(s)
        path = self.recs_path()
        with open(path, "wb") as f:
            pickle.dump(recs, f)
        return path, len(recs)


class SubcategoriesLtr(SubcategoriesHeuristicRanker):
    """Real Learning-to-Rank over subcategories with a CatBoostRanker (YetiRank):
    one query group per (user, category), documents are that category's
    subcategories. Same holdout-relevance training scheme as CategoriesLtr; the
    inherited heuristic ranker is the cold-start / no-model fallback."""
    family, model = "subcategories", "ltr"

    FEATURES = ["user_buy_cnt", "user_spend", "recency_days",
                "global_buy_cnt", "n_users", "log_global_buy_cnt"]

    def __init__(self, train_share=None, root=None, loss_function="YetiRank",
                 iterations=300, learning_rate=0.05, depth=6, random_state=42,
                 label_share=0.25):
        super().__init__(train_share, root)
        self.loss_function = loss_function
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.random_state = random_state
        self.label_share = label_share
        self._model = None

    def fit(self, orders, items, backbone=None):
        super().fit(orders, items)          # serving features (_sub_global, _u_sub) + heuristic fallback
        self._model = None
        try:
            from catboost import CatBoostRanker, Pool
        except ImportError:
            return self
        keys3 = ["user_id", "category_name", "subcategory_name"]
        o = self._fit_frame(orders)
        comp = o.copy()
        comp["order_dt"] = pd.to_datetime(comp["order_dt"])
        spend_col = "sale_amt" if "sale_amt" in comp.columns else "sale_qty"
        comp["_spend"] = pd.to_numeric(comp[spend_col], errors="coerce").fillna(0.0)
        meta = items[["product_id", "category_name", "subcategory_name"]].drop_duplicates("product_id")
        merged = _drop_cat_subcat_pair_business_rule(comp.merge(meta, on="product_id", how="inner"))
        t0, t1 = merged["order_dt"].min(), merged["order_dt"].max()
        cut = t0 + (t1 - t0) * (1.0 - self.label_share)
        feat_part, label_part = merged[merged["order_dt"] <= cut], merged[merged["order_dt"] > cut]
        if label_part.empty:
            return self
        fnow = feat_part["order_dt"].max()
        g_feat = (feat_part.groupby(["category_name", "subcategory_name"])
                  .agg(global_buy_cnt=("sale_qty", "sum"), n_users=("user_id", "nunique")).reset_index())
        u_feat = (feat_part.groupby(keys3)
                  .agg(user_buy_cnt=("sale_qty", "sum"), user_spend=("_spend", "sum"),
                       last_dt=("order_dt", "max")).reset_index())
        u_feat["recency_days"] = (fnow - u_feat["last_dt"]).dt.days.astype(float)
        u_feat = u_feat.drop(columns=["last_dt"])
        rel = label_part.groupby(keys3)["sale_qty"].sum().reset_index(name="relevance")
        cand = pd.concat([u_feat[keys3], rel[keys3]]).drop_duplicates()
        train = (cand.merge(u_feat, on=keys3, how="left")
                     .merge(g_feat, on=["category_name", "subcategory_name"], how="left")
                     .merge(rel, on=keys3, how="left"))
        train["relevance"] = train["relevance"].fillna(0.0).clip(lower=0.0)
        train[["user_buy_cnt", "user_spend"]] = train[["user_buy_cnt", "user_spend"]].fillna(0.0)
        train["recency_days"] = train["recency_days"].fillna(9999.0)
        train[["global_buy_cnt", "n_users"]] = train[["global_buy_cnt", "n_users"]].fillna(0.0)
        train["log_global_buy_cnt"] = np.log1p(train["global_buy_cnt"])
        # query group = (user, category)
        train["_grp"] = train["user_id"].astype(str) + "||" + train["category_name"].astype(str)
        g = train.groupby("_grp")["relevance"]
        train = train[(g.transform("size") >= 2) & (g.transform("max") > 0)]
        if train.empty:
            return self
        train = train.sort_values("_grp")   # CatBoost needs contiguous groups
        model = CatBoostRanker(
            loss_function=self.loss_function, iterations=self.iterations,
            learning_rate=self.learning_rate, depth=self.depth,
            random_seed=self.random_state, verbose=False,
        )
        model.fit(Pool(data=train[self.FEATURES], label=train["relevance"].to_numpy(),
                       group_id=train["_grp"].to_numpy()))
        self._model = model
        return self

    def recommend(self, key, n_items=None):
        n = n_items or self.store_n
        if self._model is None:
            return super().recommend(key, n)
        user_id, category_name = key
        global_sub = self._sub_global[self._sub_global["category_name"] == category_name]
        if global_sub.empty:
            return []
        cols = ["subcategory_name", "user_buy_cnt", "user_spend", "recency_days"]
        try:
            ur = self._u_sub.loc[[(user_id, category_name)], cols]
        except KeyError:
            return super().recommend(key, n)   # cold-start (user, category) -> heuristic
        feat = global_sub.merge(ur, on="subcategory_name", how="left")
        feat[["user_buy_cnt", "user_spend"]] = feat[["user_buy_cnt", "user_spend"]].fillna(0.0)
        feat["recency_days"] = feat["recency_days"].fillna(9999.0)
        feat[["global_buy_cnt", "n_users"]] = feat[["global_buy_cnt", "n_users"]].fillna(0.0)
        feat["log_global_buy_cnt"] = np.log1p(feat["global_buy_cnt"])
        feat["score"] = self._model.predict(feat[self.FEATURES])
        return feat.sort_values("score", ascending=False)["subcategory_name"].tolist()[:n]

    def save_recommendations(self, orders, items, n_items=None, max_keys=None):
        if self._model is None:
            return super().save_recommendations(orders, items, n_items, max_keys)
        n = n_items or self.store_n
        pairs = self._u_sub.index.unique()
        if max_keys is not None and len(pairs) > max_keys:
            pairs = pairs[:max_keys]
        pairs_df = pd.DataFrame(list(pairs), columns=["user_id", "category_name"])
        base = pairs_df.merge(self._sub_global, on="category_name", how="inner")
        feat = base.merge(self._u_sub.reset_index(),
                          on=["user_id", "category_name", "subcategory_name"], how="left")
        feat[["user_buy_cnt", "user_spend"]] = feat[["user_buy_cnt", "user_spend"]].fillna(0.0)
        feat["recency_days"] = feat["recency_days"].fillna(9999.0)
        feat[["global_buy_cnt", "n_users"]] = feat[["global_buy_cnt", "n_users"]].fillna(0.0)
        feat["log_global_buy_cnt"] = np.log1p(feat["global_buy_cnt"])
        feat["score"] = self._model.predict(feat[self.FEATURES])
        feat = feat.sort_values(["user_id", "category_name", "score"], ascending=[True, True, False])
        top = feat.groupby(["user_id", "category_name"], sort=False).head(n)
        recs: dict = {}
        for u, c, s in top[["user_id", "category_name", "subcategory_name"]].itertuples(index=False, name=None):
            recs.setdefault((u, c), []).append(s)
        path = self.recs_path()
        with open(path, "wb") as f:
            pickle.dump(recs, f)
        return path, len(recs)


# ===========================================================================
# products (subcategory page)
#   learned key = (user, category, subcategory) → list[product_id]
#   popular key = (category, subcategory)
# ===========================================================================
class ProductsPopular(BaseRecommender):
    family, model = "products", "popular"

    def fit(self, orders, items, backbone=None):
        o = self._fit_frame(orders)
        meta = items[["product_id", "category_name", "subcategory_name"]].copy()
        vol = o.groupby("product_id")["sale_qty"].sum()
        meta["_v"] = meta["product_id"].map(vol).fillna(0.0)
        self._rank = {
            key: g.sort_values("_v", ascending=False)["product_id"].tolist()
            for key, g in meta.groupby(["category_name", "subcategory_name"])
        }
        return self

    def recommend(self, key, n_items=None):
        return self._rank.get(tuple(key), [])[: (n_items or self.store_n)]

    def all_keys(self, orders, items):
        return list(self._rank)


class ProductsAls(BaseRecommender):
    family, model = "products", "als"

    def __init__(self, train_share=None, root=None, factors=20, regularization=0.1,
                 iterations=15, random_state=42, repeat_weight=2.0):
        super().__init__(train_share, root)
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.random_state = random_state
        self.repeat_weight = repeat_weight

    def fit(self, orders, items, backbone=None):
        if backbone is None:
            backbone = InfiniteAls(
                self.train_share, self.root, factors=self.factors,
                regularization=self.regularization, iterations=self.iterations,
                random_state=self.random_state,
            ).fit(orders, items).backbone_
        self._model = backbone["model"]
        self._mat = backbone["mat"]
        self._uenc = backbone["uenc"]
        self._ienc = backbone["ienc"]
        self._idec = backbone["idec"]
        self._sub_pids = _subcat_product_ids(items)
        return self

    def recommend(self, key, n_items=None):
        n = n_items or self.store_n
        user_id, cat, sub = key
        ui = self._uenc.get(user_id)
        if ui is None or ui >= self._model.user_factors.shape[0]:
            return []
        # raw full-length item vectors: ALS score and own-buy-rate
        als = self._model.item_factors @ self._model.user_factors[ui]   # (n_items,)
        own = np.asarray(self._mat[ui].todense()).flatten()             # (n_items,)
        # rank the products of this subcategory by blended standardized score
        idxs = [self._ienc[p] for p in self._sub_pids.get((cat, sub), []) if p in self._ienc]
        idxs = [i for i in idxs if i < als.shape[0]]
        if not idxs:
            return []
        final = _standardize(als[idxs]) + self.repeat_weight * _standardize(own[idxs])
        top = np.argsort(final)[::-1][:n]
        return [self._idec[idxs[i]] for i in top if idxs[i] in self._idec]

    def save_recommendations(self, orders, items, n_items=None, max_keys=None):
        """Batched by user: each user's ALS score vector is built once, then
        sliced for every subcategory they shopped — instead of re-scoring (and
        re-slicing the sparse matrix) once per triple."""
        from collections import defaultdict

        n = n_items or self.store_n
        keys = self.all_keys(orders, items)
        if max_keys is not None and len(keys) > max_keys:
            keys = keys[:max_keys]
        by_user = defaultdict(list)
        for user_id, cat, sub in keys:
            by_user[user_id].append((cat, sub))

        n_model_users = self._model.user_factors.shape[0]
        recs = {}
        for user_id, pairs in by_user.items():
            ui = self._uenc.get(user_id)
            if ui is None or ui >= n_model_users:
                continue
            # raw item vectors built once per user, then sliced for each subcategory
            als = self._model.item_factors @ self._model.user_factors[ui]
            own = np.asarray(self._mat[ui].todense()).flatten()
            for cat, sub in pairs:
                idxs = [self._ienc[p] for p in self._sub_pids.get((cat, sub), []) if p in self._ienc]
                idxs = [i for i in idxs if i < als.shape[0]]
                if not idxs:
                    continue
                final = _standardize(als[idxs]) + self.repeat_weight * _standardize(own[idxs])
                top = np.argsort(final)[::-1][:n]
                r = [self._idec[idxs[i]] for i in top if idxs[i] in self._idec]
                if r:
                    recs[(user_id, cat, sub)] = r
        path = self.recs_path()
        with open(path, "wb") as f:
            pickle.dump(recs, f)
        return path, len(recs)

    def all_keys(self, orders, items):
        o = self._fit_frame(orders)
        meta = items[["product_id", "category_name", "subcategory_name"]].drop_duplicates("product_id")
        merged = o.merge(meta, on="product_id", how="inner")
        triples = merged[["user_id", "category_name", "subcategory_name"]].drop_duplicates()
        return list(map(tuple, triples.itertuples(index=False, name=None)))


class ProductsTifuKnn(BaseRecommender):
    family, model = "products", "tifu_knn"

    def __init__(self, train_share=None, root=None, alpha=0.003, max_items=100000,
                 n_neighbors=50, repeat_weight=8.0):
        super().__init__(train_share, root)
        self.alpha = alpha
        self.max_items = max_items
        self.n_neighbors = n_neighbors
        self.repeat_weight = repeat_weight

    def fit(self, orders, items, backbone=None):
        if backbone is None:
            o = self._fit_frame(orders)
            kw = dict(alpha=self.alpha, weighting="qty_recency", qty_clip_lower=None,
                      qty_clip_upper=20, max_items=self.max_items, dtype=np.float32)
            agg, X = create_weighted_interaction_matrix(o, apply_idf=True, **kw)
            _, Xp = create_weighted_interaction_matrix(o, apply_idf=False, **kw)
            row_norms = np.sqrt(np.asarray(X.power(2).sum(axis=1))).flatten()
            row_norms[row_norms == 0] = 1.0
            uv = X.multiply(1.0 / row_norms[:, None]).tocsr()
            p2i = agg.attrs["item_encoder"]
            i2p = agg.attrs["item_decoder"]
            backbone = {"uv": uv, "raw": X, "personal": Xp, "uenc": agg.attrs["user_encoder"],
                        "pids": [i2p[i] for i in range(len(p2i))], "p2i": p2i}
        self._uv = backbone["uv"]
        self._raw = backbone["raw"]
        self._personal = backbone["personal"]
        self._uenc = backbone["uenc"]
        self._p2i = backbone["p2i"]
        self._sub_pids = _subcat_product_ids(items)
        return self

    def recommend(self, key, n_items=None):
        n = n_items or self.store_n
        user_id, cat, sub = key
        ui = self._uenc.get(user_id)
        if ui is None:
            return []
        scores = _tifu_scores(self._uv, self._raw, self._personal, ui, self.n_neighbors, self.repeat_weight)
        scored = [(scores[self._p2i[p]], p) for p in self._sub_pids.get((cat, sub), []) if p in self._p2i]
        if not scored:
            return []
        scored.sort(reverse=True)
        return [p for _, p in scored[:n]]

    def save_recommendations(self, orders, items, n_items=None, max_keys=None):
        """Batched precompute: each user's neighbour scores are computed once,
        then sliced for every subcategory they shopped — otherwise the O(users)
        similarity would be recomputed per triple and never finish."""
        from collections import defaultdict

        n = n_items or self.store_n
        keys = self.all_keys(orders, items)
        if max_keys is not None and len(keys) > max_keys:
            keys = keys[:max_keys]
        by_user = defaultdict(list)
        for user_id, cat, sub in keys:
            by_user[user_id].append((cat, sub))

        recs = {}
        for user_id, pairs in by_user.items():
            ui = self._uenc.get(user_id)
            if ui is None:
                continue
            scores = _tifu_scores(self._uv, self._raw, self._personal, ui, self.n_neighbors, self.repeat_weight)
            for cat, sub in pairs:
                scored = [(scores[self._p2i[p]], p) for p in self._sub_pids.get((cat, sub), []) if p in self._p2i]
                if not scored:
                    continue
                scored.sort(reverse=True)
                recs[(user_id, cat, sub)] = [p for _, p in scored[:n]]
        path = self.recs_path()
        with open(path, "wb") as f:
            pickle.dump(recs, f)
        return path, len(recs)

    def all_keys(self, orders, items):
        o = self._fit_frame(orders)
        meta = items[["product_id", "category_name", "subcategory_name"]].drop_duplicates("product_id")
        merged = o.merge(meta, on="product_id", how="inner")
        triples = merged[["user_id", "category_name", "subcategory_name"]].drop_duplicates()
        return list(map(tuple, triples.itertuples(index=False, name=None)))


# ===========================================================================
# Registry + one-for-all driver
# ===========================================================================
FAMILY_MODELS = {
    "similar":       [SimilarPopular, SimilarEase],
    "infinite":      [InfinitePopular, InfiniteAls, InfiniteTifuKnn],
    "categories":    [CategoriesPopular, CategoriesHeuristicRanker, CategoriesLtr],
    "subcategories": [SubcategoriesPopular, SubcategoriesHeuristicRanker, SubcategoriesLtr],
    "products":      [ProductsPopular, ProductsAls, ProductsTifuKnn],
}


def build_all(orders, items, train_share: float | None = None, save_recs: bool = True,
              max_keys: int | None = None, verbose: bool = True):
    """Fit, save, and precompute recommendations for every pipeline.

    * ``train_share=None`` → production run: everything is fitted on all data and
      written under ``src/prod/...`` (this is what ``recommend.py`` serves).
    * ``0 < train_share < 1`` → offline-eval run: fitted on the temporal train
      slice and written under ``src/offline_eval/...``.

    ALS and TIFU-KNN backbones are trained once and shared with the matching
    ``products`` model. The two user-based TIFU surfaces (infinite + products)
    also share a single per-user score pass (see ``precompute_tifu_pair``), so
    the most expensive step runs once, not twice.

    Returns ``{family: {model: fitted_instance}}``.
    """
    built = {fam: {} for fam in FAMILY_MODELS}
    t_start = time.time()
    fit_t, rec_t, rec_n = {}, {}, {}

    def _fit(inst, backbone=None):
        _t = time.time()
        inst.fit(orders, items, backbone=backbone)
        fit_t[f"{inst.family}/{inst.model}"] = time.time() - _t
        return inst

    # Shared backbones — fit once, reuse for the products/* siblings.
    inf_als = _fit(InfiniteAls(train_share=train_share))
    inf_tifu = _fit(InfiniteTifuKnn(train_share=train_share))
    als_bb, tifu_bb = inf_als.backbone_, inf_tifu.backbone_

    instances = {}
    for family, classes in FAMILY_MODELS.items():
        for cls in classes:
            if cls is InfiniteAls:
                inst = inf_als
            elif cls is InfiniteTifuKnn:
                inst = inf_tifu
            elif cls is ProductsAls:
                inst = _fit(ProductsAls(train_share=train_share), backbone=als_bb)
            elif cls is ProductsTifuKnn:
                inst = _fit(ProductsTifuKnn(train_share=train_share), backbone=tifu_bb)
            else:
                inst = _fit(cls(train_share=train_share))
            instances[f"{family}/{inst.model}"] = inst
            built[family][inst.model] = inst

    for inst in instances.values():
        inst.save_model()

    if save_recs:
        # infinite/tifu_knn + products/tifu_knn share ONE per-user score pass.
        _t = time.time()
        n_inf, n_prod = precompute_tifu_pair(
            inf_tifu, instances["products/tifu_knn"], orders, items, max_keys=max_keys)
        rec_t["infinite/tifu_knn"], rec_n["infinite/tifu_knn"] = time.time() - _t, n_inf
        rec_t["products/tifu_knn"], rec_n["products/tifu_knn"] = 0.0, n_prod
        for name, inst in instances.items():
            if name in ("infinite/tifu_knn", "products/tifu_knn"):
                continue
            _t = time.time()
            _, cnt = inst.save_recommendations(orders, items, max_keys=max_keys)
            rec_t[name], rec_n[name] = time.time() - _t, cnt

    if verbose:
        for family, classes in FAMILY_MODELS.items():
            for cls in classes:
                name = f"{family}/{cls.model}"
                inst = instances[name]
                ft = fit_t.get(name, 0.0)
                if save_recs:
                    shared = " (shared)" if name == "products/tifu_knn" else ""
                    recs = f"recs {rec_n.get(name, 0):>7} keys {rec_t.get(name, 0.0):6.1f}s{shared}"
                else:
                    recs = "recs skipped"
                print(f"[{inst.mode}] {name:24s} fit {ft:6.1f}s | {recs}")
        total = time.time() - t_start
        print(f"\n[{'offline_eval' if train_share else 'prod'}] build_all total: "
              f"{total:.1f}s ({total / 60:.1f} min)")
    return built


def _models_dir(family: str, train_share: float | None, root: str | None = None) -> str:
    mode = "offline_eval" if train_share else "prod"
    return os.path.join(root or _SRC, mode, "models", family)


def models_exist(train_share: float | None = None, root: str | None = None) -> bool:
    """True only if the saved model pickle for *every* family/model is on disk."""
    for family, classes in FAMILY_MODELS.items():
        for cls in classes:
            if not os.path.exists(os.path.join(_models_dir(family, train_share, root), f"{cls.model}.pickle")):
                return False
    return True


def load_all(train_share: float | None = None, root: str | None = None, verbose: bool = True):
    """Load the fitted pipelines saved by ``build_all``/``save_model`` — the same
    ``{family: {model: instance}}`` structure, ready for ``.recommend``, without
    retraining. ``train_share`` picks the folder (offline_eval vs prod).

    Each pickle is a whole fitted instance, so this only works if the class code
    hasn't changed incompatibly since it was saved; if it has, delete the folder
    (or pass ``force`` in the caller) to rebuild.
    """
    built = {fam: {} for fam in FAMILY_MODELS}
    missing = []
    for family, classes in FAMILY_MODELS.items():
        for cls in classes:
            path = os.path.join(_models_dir(family, train_share, root), f"{cls.model}.pickle")
            if not os.path.exists(path):
                missing.append(f"{family}/{cls.model}")
                continue
            with open(path, "rb") as f:
                built[family][cls.model] = pickle.load(f)
    if verbose:
        mode = "offline_eval" if train_share else "prod"
        n = sum(len(v) for v in built.values())
        tail = f" (missing: {', '.join(missing)})" if missing else ""
        print(f"loaded {n} models from src/{mode}/models/{tail}")
    return built
