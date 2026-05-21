from ecommerce_rec.metrics import average_precision_at_k, evaluate_ranking, recall_at_k


def test_recall_at_k():
    assert recall_at_k({1, 2, 3}, [3, 10, 11], 3) == 1 / 3


def test_average_precision_at_k():
    value = average_precision_at_k({2, 4}, [2, 3, 4], 3)
    assert round(value, 4) == 0.8333


def test_evaluate_ranking_contains_metrics():
    metrics = evaluate_ranking({1: {10}, 2: {20}}, {1: [10, 11], 2: [11, 20]}, k_values=(1, 2), catalog_size=10)
    assert metrics["recall@1"] == 0.5
    assert metrics["hit_rate@2"] == 1.0
    assert 0 < metrics["coverage@2"] <= 1
