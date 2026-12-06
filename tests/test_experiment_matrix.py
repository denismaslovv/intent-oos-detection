"""Проверки полной матрицы и оценки на исходных 10 классах."""
import csv
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_core_f1_keeps_errors_predicted_outside_core():
    from src.run_experiment import core_macro_f1

    result = core_macro_f1(
        ["a", "a", "b", "b", "c", "c"],
        ["a", "c", "b", "a", "c", "c"], ["a", "b"],
    )
    assert result == pytest.approx((0.5 + 2 / 3) / 2)


def test_modified_protocol_is_rejected(tmp_path):
    from src import run_experiment as experiment

    config = json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))
    config["status"] += " (изменено)"
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        experiment.run_experiment(changed, tmp_path, tmp_path / "invalid", k=10, seed=17)


@pytest.mark.parametrize("k, seed", [(15, 17), (10, 999)])
def test_pair_outside_frozen_protocol_is_rejected(k, seed, tmp_path):
    from src.run_experiment import run_experiment

    with pytest.raises(ValueError, match="K и seed"):
        run_experiment(ROOT / "configs/experiment.json", tmp_path, tmp_path / "invalid", k, seed)


def test_matrix_export_rejects_missing_or_repeated_runs(tmp_path):
    from src.run_experiment import write_matrix_metrics

    config = json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))
    destination = tmp_path / "metrics.csv"
    for incomplete in ([], [{"k": 10, "seed": 17}] * 9):
        with pytest.raises(ValueError, match="матриц"):
            write_matrix_metrics(incomplete, config, destination)
        assert not destination.exists()


def test_threshold_curve_uses_same_inclusive_boundary():
    from src.plot_results import acceptance_curve

    scores = [0.1, 0.5, 0.5]
    thresholds = [0.0, 0.1, 0.5, 0.500001, 1.0]
    np.testing.assert_allclose(acceptance_curve(scores, thresholds), [1, 1, 2 / 3, 0, 0])


@pytest.mark.parametrize("args", [[], ["--output-dir", "results/reproduction"]])
def test_cli_requires_working_directory_outside_published_results(args):
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "src/run_experiment.py", *args],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "--output-dir" in completed.stderr


def test_plot_rejects_wrong_grid_even_with_27_unique_rows(tmp_path):
    from src.plot_results import read_matrix
    from src.result_schema import COLUMN_LABELS

    path = tmp_path / "metrics.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMN_LABELS.values())
        for k, seed, method in itertools.product((10, 20, 40), (17, 42, 123), ("no_reject", "confidence", "cosine")):
            writer.writerow([k, seed, method] + [0] * (len(COLUMN_LABELS) - 3))
    with pytest.raises(ValueError, match="полная матрица"):
        read_matrix(path)


def test_full_matrix_cli_has_27_verified_rows_and_three_figures(tmp_path):
    from sklearn.metrics import accuracy_score, f1_score
    from src.plot_results import create_figures, read_matrix
    from src.result_schema import DECISION_COLUMNS, SCORE_COLUMNS

    output = tmp_path / "matrix"
    data_dir = Path(os.environ.get("CLINC150_DATA_DIR", ROOT / "data"))
    completed = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", str(ROOT / "src/run_experiment.py"),
         "--all", "--data-dir", str(data_dir), "--output-dir", str(output)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    table = {(r["k"], r["seed"], r["method"]): r for r in read_matrix(output / "metrics.csv")}
    assert table.keys() == set(itertools.product((10, 20, 30), (17, 42, 123), DECISION_COLUMNS))
    runs = []
    for run_path in sorted((output / "runs").iterdir()):
        run = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
        runs.append(run)
        k, seed = run["k"], run["seed"]
        assert run["split_sizes"]["train"] == 100 * k
        with (run_path / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
            predictions = list(csv.DictReader(file))
        assert len(predictions) == 1300 + 50 * k
        group_sizes = {"known_test": 30 * k, "val": 20 * k, "original_oos_test": 1000, "near_oos_test": 300}
        groups = {name: [r for r in predictions if r["группа"] == name] for name in group_sizes}
        assert {name: len(rows) for name, rows in groups.items()} == group_sizes
        known = groups["known_test"]
        core = [row for row in known if row["истинная_метка"] in run["core_intents"]]
        assert len(core) == 300
        true, predicted = ([r[key] for r in known] for key in ("истинная_метка", "прогноз"))
        for method in run["methods"]:
            method_id = method["method"]
            assert table[(k, seed, method_id)] == {
                "k": k, "seed": seed, "target_validation_acceptance": run["target_validation_acceptance"], **method,
            }
            assert method["core_n"] == 300
            assert method["known_n"] == 30 * k
            assert method["macro_f1_no_reject"] == pytest.approx(f1_score(
                true, predicted, labels=run["known_intents"], average="macro",
            ))
            assert method["macro_f1_core_no_reject"] == pytest.approx(f1_score(
                [r["истинная_метка"] for r in core], [r["прогноз"] for r in core],
                labels=run["core_intents"], average="macro",
            ))
            assert method["accuracy_no_reject"] == accuracy_score(true, predicted)
            decision = DECISION_COLUMNS[method_id]
            threshold = method["threshold"]
            score = SCORE_COLUMNS.get(method_id)
            if score is None:
                assert threshold is None
            else:
                assert threshold is not None
            accepted_counts = {}
            for group, rows in groups.items():
                actual = [row[decision] for row in rows]
                if score is None:
                    expected = ["True"] * len(rows)
                else:
                    assert threshold is not None
                    expected = [str(float(row[score]) >= threshold) for row in rows]
                assert actual == expected, (k, seed, method_id, group)
                accepted_counts[group] = actual.count("True")
            assert method["known_rejected"] == len(known) - accepted_counts["known_test"]
            assert method["known_correct_accepted"] == sum(
                r[decision] == "True" and r["истинная_метка"] == r["прогноз"] for r in known
            )
            assert method["frr"] == method["known_rejected"] / (30 * k)
            assert method["correct_routing_rate"] == method["known_correct_accepted"] / (30 * k)
            for group, suffix, n in (("original_oos_test", "original_oos", 1000), ("near_oos_test", "near_oos", 300)):
                assert method[suffix + "_n"] == n
                accepted = accepted_counts[group]
                assert method[suffix + "_accepted"] == accepted
                assert method["far_" + suffix] == accepted / n
            assert method["validation_n"] == 20 * k
            assert method["validation_accepted"] == accepted_counts["val"]
            assert method["validation_acceptance"] == method["validation_accepted"] / (20 * k)
            if score is not None:
                assert threshold == sorted(float(r[score]) for r in groups["val"])[k]
                assert method["validation_acceptance"] >= 0.95
    assert {(run["k"], run["seed"]) for run in runs} == set(itertools.product((10, 20, 30), (17, 42, 123)))
    assert len(runs) == 9
    assert len({json.dumps(run["evaluation_signatures"], sort_keys=True) for run in runs}) == 1
    for seed in (17, 42, 123):
        same_seed = sorted((run for run in runs if run["seed"] == seed), key=lambda run: run["k"])
        assert set(same_seed[0]["known_intents"]) < set(same_seed[1]["known_intents"]) < set(same_seed[2]["known_intents"])
        assert all(run["core_intents"] == same_seed[0]["known_intents"] for run in same_seed)
    for name in ("far_by_k.png", "macro_f1_by_k.png", "rejection_tradeoff.png"):
        image = (output / "figures" / name).read_bytes()
        assert image.startswith(b"\x89PNG\r\n\x1a\n") and len(image) > 10000

    reference_path = output / "runs/k10_seed17/metrics.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    reference["methods"][1]["threshold"] += 0.01
    original = reference_path.read_bytes()
    try:
        reference_path.write_text(json.dumps(reference), encoding="utf-8")
        with pytest.raises(ValueError, match="не совпадают со сводной таблицей"):
            create_figures(output)
    finally:
        reference_path.write_bytes(original)
