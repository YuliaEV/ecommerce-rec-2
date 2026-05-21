from pathlib import Path

from ecommerce_rec.recommenders import load_model
from ecommerce_rec.train import run_training
from scripts.make_smoke_data import make_smoke_data


def test_training_smoke(tmp_path):
    data_dir = tmp_path / "raw"
    make_smoke_data(data_dir, n_users=40, n_items=25, random_state=42)
    model_path = tmp_path / "model.bin"
    metrics = run_training(
        events_path=data_dir / "events.csv",
        item_properties_path=data_dir / "item_properties.csv",
        model_out=model_path,
        validation_days=14,
        max_eval_users=20,
    )
    assert model_path.exists()
    assert "best_model" in metrics
    model = load_model(model_path)
    assert model.global_items
    assert model.recommend(k=5)
