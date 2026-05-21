import pandas as pd

from ecommerce_rec.io import normalize_event_frame
from ecommerce_rec.recommenders import HybridItemRecommender, load_model, save_model


def _events():
    base = pd.Timestamp("2024-01-01")
    rows = []
    for user, items in [(1, [10, 11, 12]), (2, [10, 11, 13]), (3, [20, 21, 22])]:
        for idx, item in enumerate(items):
            rows.append({
                "timestamp": int((base + pd.Timedelta(days=idx)).timestamp() * 1000),
                "visitorid": user,
                "event": "addtocart" if idx > 0 else "view",
                "itemid": item,
                "transactionid": "",
            })
    return normalize_event_frame(pd.DataFrame(rows))


def test_recommender_returns_items():
    model = HybridItemRecommender(k_similar=10, min_item_interactions=1).fit(_events())
    recs = model.recommend(visitorid=1, k=3)
    assert recs
    assert all(rec.item_id != 12 for rec in recs[:1])


def test_model_roundtrip(tmp_path):
    model = HybridItemRecommender(k_similar=10, min_item_interactions=1).fit(_events())
    path = tmp_path / "model.bin"
    save_model(model, path)
    loaded = load_model(path)
    assert loaded.recommend(visitorid=1, k=2)
