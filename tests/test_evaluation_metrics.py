import numpy as np

from src.evaluation.metrics import binary_classification_metrics


def test_perfect_separation():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_classification_metrics(y_true, y_prob)
    assert m["roc_auc"] == 1.0
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0


def test_single_class_present_returns_nan_auc_not_crash():
    y_true = np.array([1, 1, 1])
    y_prob = np.array([0.6, 0.7, 0.9])
    m = binary_classification_metrics(y_true, y_prob)
    assert np.isnan(m["roc_auc"])
    assert np.isnan(m["pr_auc"])
    assert m["accuracy"] == 1.0  # accuracy is still well-defined


def test_threshold_affects_precision_recall():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.3, 0.4, 0.6, 0.7])
    loose = binary_classification_metrics(y_true, y_prob, threshold=0.1)
    strict = binary_classification_metrics(y_true, y_prob, threshold=0.9)
    assert loose["recall"] >= strict["recall"]


def test_metrics_dict_has_expected_keys():
    y_true = np.array([0, 1])
    y_prob = np.array([0.2, 0.8])
    m = binary_classification_metrics(y_true, y_prob)
    assert set(m.keys()) == {"roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy"}
