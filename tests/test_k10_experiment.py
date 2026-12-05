"""Проверки расчётов на небольших примерах и совместимого запуска K=10."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_split_construction_preserves_source_rows_and_duplicates():
    from src import run_experiment as experiment

    data = {
        "train": [["повтор", "known"], ["повтор", "known"], ["near train", "near"]],
        "val": [["validation only", "known"], ["near val", "near"]],
        "test": [["test only", "known"], ["повтор", "near"], ["unused", "other"]],
        "oos_test": [["original", "oos"]],
    }
    groups = experiment.prepare_subsets(data, ["known"], ["near"])
    assert groups == {
        "train": data["train"][:2], "val": data["val"][:1],
        "known_test": data["test"][:1], "near_oos_test": data["test"][1:2],
        "original_oos_test": data["oos_test"],
    }
    with pytest.raises(ValueError, match="пересекаются"):
        experiment.prepare_subsets(data, ["known"], ["known"])


def test_threshold_is_largest_observed_score_accepting_at_least_target():
    from src import run_experiment as experiment

    scores = [i / 20 for i in range(20)]
    threshold = experiment.select_threshold(scores, 0.95)
    assert threshold == pytest.approx(0.05)
    assert experiment.accept_scores([0.049, 0.05, 0.9], threshold).tolist() == [False, True, True]
    tied = [0.1, 0.1] + [0.8] * 18
    assert experiment.select_threshold(tied, 0.95) == 0.1
    assert experiment.accept_scores(tied, 0.1).mean() == 1.0
    assert experiment.select_threshold([0.4], 0.95) == 0.4
    assert experiment.select_threshold([0.1, 0.9], 1.0) == 0.1
    for invalid in ([], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            experiment.select_threshold(invalid, 0.95)
    for invalid_target in (0, 1.01):
        with pytest.raises(ValueError):
            experiment.select_threshold([0.5], invalid_target)


def test_metric_denominators_include_rejected_and_misclassified_known():
    from src import run_experiment as experiment

    result = experiment.evaluate_decisions(
        ["a", "a", "b", "b"], ["a", "b", "b", "a"],
        [True, True, False, False], [True, False, False], [True, True], ["a", "b"],
    )
    assert result["known_n"] == 4
    assert result["known_rejected"] == 2
    assert result["known_correct_accepted"] == 1
    assert result["frr"] == 0.5
    assert result["correct_routing_rate"] == 0.25
    assert result["accuracy_no_reject"] == 0.5
    assert result["macro_f1_no_reject"] == 0.5
    assert result["original_oos_n"] == 3
    assert result["original_oos_accepted"] == 1
    assert result["far_original_oos"] == pytest.approx(1 / 3)
    assert result["near_oos_n"] == result["near_oos_accepted"] == 2
    assert result["far_near_oos"] == 1.0
    for known_accept, original_accept, near_accept in (([], [True], [True]), ([True], [], [True]), ([True], [True], [])):
        with pytest.raises(ValueError):
            experiment.evaluate_decisions(["a"], ["a"], known_accept, original_accept, near_accept, ["a"])


def test_training_vocabulary_and_cosine_use_only_individual_train_rows():
    import numpy as np
    from src import run_experiment as experiment

    config = {
        "vectorizer": {"type": "TfidfVectorizer", "ngram_range": [1, 1], "norm": "l2"},
        "classifier": {"type": "LogisticRegression", "C": 1.0, "solver": "lbfgs", "max_iter": 1000},
    }
    train = [["apple", "a"], ["pear", "a"], ["train", "b"], ["bus", "b"]]
    vectorizer, classifier, train_matrix = experiment.fit_model(train, config, seed=17)
    vocabulary = dict(vectorizer.vocabulary_)
    idf = vectorizer.idf_.copy()
    predicted, confidence, cosine = experiment.score_queries(
        vectorizer, classifier, train_matrix, ["apple", "validationonly", "apple pear"],
    )
    assert vectorizer.vocabulary_ == vocabulary
    np.testing.assert_array_equal(vectorizer.idf_, idf)
    assert "validationonly" not in vocabulary
    assert train_matrix.shape[0] == len(train)
    assert cosine.tolist() == pytest.approx([1.0, 0.0, 1 / np.sqrt(2)])
    assert predicted[0] == "a"
    assert set(predicted) <= {"a", "b"}
    assert np.all((confidence >= 0.5) & (confidence <= 1))


def test_legacy_cli_runs_reference_pair(tmp_path):
    import csv
    import json
    import os
    import subprocess


    data_dir = Path(os.environ.get("CLINC150_DATA_DIR", ROOT / "data"))
    output = tmp_path / "result"
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(ROOT / "src/run_k10.py"),
         "--data-dir", str(data_dir), "--config", str(ROOT / "configs/experiment.json"),
         "--output-dir", str(output)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["k"] == 10 and metrics["seed"] == 17
    assert metrics["split_sizes"] == {"train": 1000, "val": 200, "known_test": 300, "near_oos_test": 300, "original_oos_test": 1000}
    assert len(metrics["methods"]) == 3
    with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        predictions = list(csv.DictReader(file))
    assert len(predictions) == 1800
    assert "текст" not in predictions[0]
    with (output / "metrics.csv").open(encoding="utf-8-sig", newline="") as file:
        methods = list(csv.DictReader(file))
    assert [(r["K"], r["seed"], r["Метод"]) for r in methods] == [
        ("10", "17", method) for method in ("no_reject", "confidence", "cosine")
    ]
    provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["configuration"]["experiments"][0]["seed"] == 17
    assert provenance["training"]["train_matrix_shape"][0] == 1000
