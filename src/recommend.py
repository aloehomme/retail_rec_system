"""Serving layer: cache-backed recommendations for similar items, personal feed, and category/product ranking."""
from __future__ import annotations

import os
import pickle

import pandas as pd

# Project root so local model paths work from any cwd (e.g. research/)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from .pipelines import read_data


# ---------------------------------------------------------------------------
# Serving layer
#
# Recommendations are computed OFFLINE by the pipeline classes in
# ``src/pipelines.py`` (run ``build_all(orders, items)``), which pickle a
# ``{key: [product_ids]}`` map per model under
# ``src/prod/recs/{family}/{model}.pickle``. At request time we load each map
# once, cache it in-process, and serve by key — a user_id, a product_id, a
# category, a ``(user, category)`` pair, or a ``(user, category, subcategory)``
# triple, depending on the surface. A cache miss (cold user/item) falls back to
# that family's precomputed popularity list.
# ---------------------------------------------------------------------------
_PROD_RECS_ROOT = os.path.join(_PROJECT_ROOT, "src", "prod", "recs")
_GLOBAL_KEY = "__global__"
_recs_cache: dict = {}   # (family, model) -> {key: [product_ids]}


def clear_recs_cache() -> None:
    """Drop the in-process recommendation cache (call after rebuilding artifacts)."""
    _recs_cache.clear()


def _ensure_items(data_items):
    if data_items is None:
        _, _, data_items = read_data(os.path.join(_PROJECT_ROOT, "src"))
    return data_items


def _load_recs(family: str, model: str) -> dict:
    """Load (once) and cache the precomputed recommendations for a family/model."""
    ck = (family, model)
    cached = _recs_cache.get(ck)
    if cached is None:
        path = os.path.join(_PROD_RECS_ROOT, family, f"{model}.pickle")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No precomputed recommendations at {path}. Run "
                f"src.pipelines.build_all(orders, items) to fill src/prod/recs/ first."
            )
        with open(path, "rb") as f:
            cached = pickle.load(f)
        _recs_cache[ck] = cached
    return cached


def _serve_ids(family, model, key, n_items, fallback=None):
    """Ids for ``key``; on a miss use ``fallback=(model, key)`` within the family."""
    ids = _load_recs(family, model).get(key)
    if not ids and fallback is not None:
        fb_model, fb_key = fallback
        ids = _load_recs(family, fb_model).get(fb_key)
    return list(ids or [])[:n_items]


def _items_in_order(data_items: pd.DataFrame, product_ids: list[str]) -> pd.DataFrame:
    """Turn a ranked list of product_ids back into a table of item info.

    Almost every recommender finishes the same way: it has picked some
    product_ids, best first, and now needs the full item rows in that exact
    order. This keeps only those products and sorts them to match the list.
    An empty list gives back an empty table.
    """
    if not product_ids:
        return data_items.head(0)
    place_in_ranking = {pid: rank for rank, pid in enumerate(product_ids)}
    chosen = data_items[data_items["product_id"].isin(product_ids)].copy()
    chosen["_order"] = chosen["product_id"].map(place_in_ranking)
    return chosen.sort_values("_order").drop(columns="_order").reset_index(drop=True)


# ------------------------------- similar_items -------------------------------
def recommend_similar_popular(product_id, data_items=None, orders=None, n_items=10, **_):
    """Most-purchased items in the seed's subcategory (similar-items baseline)."""
    data_items = _ensure_items(data_items)
    ids = _serve_ids("similar", "popular", product_id, n_items)
    return _items_in_order(data_items, ids)


def recommend_similar_ease(product_id, data_items=None, orders=None, n_items=10, **_):
    """EASE item-item similarity; falls back to popular for unseen items."""
    data_items = _ensure_items(data_items)
    ids = _serve_ids("similar", "ease", product_id, n_items, fallback=("popular", product_id))
    return _items_in_order(data_items, ids)


# ------------------------------- infinite_items ------------------------------
def recommend_infinite_popular(data_items=None, orders=None, n_items=10, exclude_product_ids=None):
    """Global top sellers (cold-start baseline)."""
    data_items = _ensure_items(data_items)
    ids = list(_load_recs("infinite", "popular").get(_GLOBAL_KEY, []))
    if exclude_product_ids:
        ex = set(exclude_product_ids)
        ids = [i for i in ids if i not in ex]
    return _items_in_order(data_items, ids[:n_items])


def recommend_infinite_als(user_id, orders=None, data_items=None, n_items=10, **_):
    """Personal feed via ALS; falls back to global popular for cold users."""
    data_items = _ensure_items(data_items)
    ids = _serve_ids("infinite", "als", user_id, n_items, fallback=("popular", _GLOBAL_KEY))
    return _items_in_order(data_items, ids)


def recommend_infinite_tifu_knn(user_id, data_items=None, orders=None, n_items=10, **_):
    """Personal feed via user-based TIFU-KNN; falls back to global popular."""
    data_items = _ensure_items(data_items)
    ids = _serve_ids("infinite", "tifu_knn", user_id, n_items, fallback=("popular", _GLOBAL_KEY))
    return _items_in_order(data_items, ids)


# ------------------------------- categories ----------------------------------
def rank_categories_popular(data_items=None, orders=None, n_cats=None, **_):
    """Global category ranking by purchase volume (non-personalized)."""
    cats = list(_load_recs("categories", "popular").get(_GLOBAL_KEY, []))
    return cats[:n_cats] if n_cats else cats


def rank_categories_heuristic(user_id, data_items=None, orders=None, n_cats=None, **_):
    """Personalized category ranking (heuristic ranker); falls back to global popular."""
    cats = _load_recs("categories", "heuristic").get(user_id)
    if not cats:
        cats = _load_recs("categories", "popular").get(_GLOBAL_KEY, [])
    cats = list(cats)
    return cats[:n_cats] if n_cats else cats


def rank_categories_ltr(user_id, data_items=None, orders=None, n_cats=None, **_):
    """Personalized category ranking (CatBoost LTR); falls back to global popular."""
    cats = _load_recs("categories", "ltr").get(user_id)
    if not cats:
        cats = _load_recs("categories", "popular").get(_GLOBAL_KEY, [])
    cats = list(cats)
    return cats[:n_cats] if n_cats else cats


# ------------------------------ subcategories --------------------------------
def rank_subcategories_popular(category_name, data_items=None, orders=None, n_subcats=None, **_):
    """Subcategory ranking within a category by volume (non-personalized)."""
    subs = list(_load_recs("subcategories", "popular").get(category_name, []))
    return subs[:n_subcats] if n_subcats else subs


def rank_subcategories_heuristic(user_id, category_name, data_items=None, orders=None, n_subcats=None, **_):
    """Personalized subcategory ranking (heuristic ranker); falls back to popular for the category."""
    subs = _load_recs("subcategories", "heuristic").get((user_id, category_name))
    if not subs:
        subs = _load_recs("subcategories", "popular").get(category_name, [])
    subs = list(subs)
    return subs[:n_subcats] if n_subcats else subs


def rank_subcategories_ltr(user_id, category_name, data_items=None, orders=None, n_subcats=None, **_):
    """Personalized subcategory ranking (CatBoost LTR); falls back to popular for the category."""
    subs = _load_recs("subcategories", "ltr").get((user_id, category_name))
    if not subs:
        subs = _load_recs("subcategories", "popular").get(category_name, [])
    subs = list(subs)
    return subs[:n_subcats] if n_subcats else subs


# --------------------------- products (subcat page) --------------------------
def get_subcategory_products(category_name, subcategory_name, data_items, orders=None, n_items=10):
    """Top products in a subcategory by volume — the precomputed popular ranking."""
    ids = list(_load_recs("products", "popular").get((category_name, subcategory_name), []))
    return _items_in_order(data_items, ids[:n_items])


def rank_products_popular(category_name, subcategory_name, data_items=None, orders=None, n_items=20, **_):
    """Popularity baseline for a subcategory page."""
    data_items = _ensure_items(data_items)
    ids = list(_load_recs("products", "popular").get((category_name, subcategory_name), []))
    return _items_in_order(data_items, ids[:n_items])


def rank_products_als(user_id, category_name, subcategory_name, data_items=None, orders=None, n_items=20, **_):
    """ALS ranking of a subcategory's products; falls back to popular on a miss."""
    data_items = _ensure_items(data_items)
    ids = _serve_ids("products", "als", (user_id, category_name, subcategory_name), n_items,
                     fallback=("popular", (category_name, subcategory_name)))
    return _items_in_order(data_items, ids)


def rank_products_tifu_knn(user_id, category_name, subcategory_name, data_items=None, orders=None, n_items=20, **_):
    """TIFU-KNN ranking of a subcategory's products; falls back to popular on a miss."""
    data_items = _ensure_items(data_items)
    ids = _serve_ids("products", "tifu_knn", (user_id, category_name, subcategory_name), n_items,
                     fallback=("popular", (category_name, subcategory_name)))
    return _items_in_order(data_items, ids)
