"""Обучение, оценка и сохранение результатов на CLINC150."""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import warnings
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_json  # noqa: E402
from src.generate_class_sets import generate_config, sha256  # noqa: E402
from src.plot_results import create_figures  # noqa: E402
from src.result_schema import COLUMN_LABELS, DECISION_COLUMNS, METHOD_NAMES, REFERENCE_RUN, SCORE_COLUMNS  # noqa: E402

FROZEN_CONFIG_SHA256 = "26506b9eee90a5a4edd126b041ec44f4287a3b2bed16909bf91df4cd0558f8b8"



def prepare_subsets(data, known_intents, near_intents):
    """Отбор запросов без перемешивания и удаления повторов."""
    known, near = set(known_intents), set(near_intents)
    if known & near:
        raise ValueError("Поддерживаемые и исключённые намерения пересекаются")
    return {
        "train": [row for row in data["train"] if row[1] in known],
        "val": [row for row in data["val"] if row[1] in known],
        "known_test": [row for row in data["test"] if row[1] in known],
        "near_oos_test": [row for row in data["test"] if row[1] in near],
        "original_oos_test": list(data["oos_test"]),
    }


def select_threshold(validation_scores, target_acceptance):
    """Наибольший наблюдаемый порог, при котором соблюдается целевая доля без отказа."""
    scores = np.asarray(validation_scores, dtype=float)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Оценки на валидации должны быть конечными и образовывать непустой вектор")
    if not 0 < target_acceptance <= 1:
        raise ValueError("Целевая доля должна лежать в (0, 1]")
    required = math.ceil(target_acceptance * len(scores))
    return float(np.sort(scores)[len(scores) - required])


def accept_scores(scores, threshold):
    return np.asarray(scores) >= threshold


def evaluate_decisions(y_true, y_pred, known_accept, original_accept, near_accept, labels):
    """Расчёт метрик по всем запросам каждой группы."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    known_accept, original_accept, near_accept = [
        np.asarray(values, dtype=bool) for values in (known_accept, original_accept, near_accept)
    ]
    if not (len(y_true) == len(y_pred) == len(known_accept)):
        raise ValueError("Число меток, прогнозов и решений для поддерживаемых запросов различается")
    if not all(len(values) for values in (y_true, original_accept, near_accept)):
        raise ValueError("Знаменатель метрики не может быть нулевым")
    rejected = int((~known_accept).sum())
    correct_accepted = int(((y_true == y_pred) & known_accept).sum())
    return {
        "accuracy_no_reject": float(accuracy_score(y_true, y_pred)),
        "macro_f1_no_reject": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "known_n": len(y_true),
        "known_rejected": rejected,
        "known_correct_accepted": correct_accepted,
        "frr": rejected / len(y_true),
        "correct_routing_rate": correct_accepted / len(y_true),
        "original_oos_n": len(original_accept),
        "original_oos_accepted": int(original_accept.sum()),
        "far_original_oos": float(original_accept.mean()),
        "near_oos_n": len(near_accept),
        "near_oos_accepted": int(near_accept.sum()),
        "far_near_oos": float(near_accept.mean()),
    }


def fit_model(train_rows, config, seed):
    """Обучение TF-IDF и классификатора на поддерживаемых намерениях."""
    vectorizer_params = {key: value for key, value in config["vectorizer"].items() if key != "type"}
    vectorizer_params["ngram_range"] = tuple(vectorizer_params.get("ngram_range", (1, 1)))
    classifier_params = {key: value for key, value in config["classifier"].items() if key != "type"}
    vectorizer = TfidfVectorizer(**vectorizer_params)
    train_matrix = vectorizer.fit_transform([row[0] for row in train_rows])
    classifier = LogisticRegression(**classifier_params, random_state=seed)
    # Несходимость останавливает запуск, а не ведёт к настройке по тестовой выборке.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        classifier.fit(train_matrix, [row[1] for row in train_rows])
    return vectorizer, classifier, train_matrix


def score_queries(vectorizer, classifier, train_matrix, texts):
    """Прогноз, максимальная вероятность и сходство с отдельными обучающими запросами."""
    matrix = vectorizer.transform(texts)
    probabilities = classifier.predict_proba(matrix)
    predicted = classifier.classes_[probabilities.argmax(axis=1)]
    similarities = cosine_similarity(matrix, train_matrix, dense_output=False)
    max_cosine = similarities.max(axis=1).toarray().ravel()
    return predicted, probabilities.max(axis=1), max_cosine


def core_macro_f1(y_true, y_pred, core_intents):
    """Macro-F1 на запросах исходных 10 классов; прогнозы вне этих классов остаются ошибками."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = np.isin(y_true, core_intents)
    return float(f1_score(
        y_true[mask], y_pred[mask], labels=core_intents,
        average="macro", zero_division=0,
    ))


def run_experiment(config_path, data_dir, output_dir, k, seed):
    """Обучение и оценка для одной пары K и seed."""
    config_path, data_dir, output_dir = map(Path, (config_path, data_dir, output_dir))
    if sha256(config_path) != FROZEN_CONFIG_SHA256:
        raise ValueError("SHA-256 конфигурации отличается от замороженного протокола")
    config = load_json(config_path.resolve())
    if k not in config["k_values"] or seed not in config["seeds"]:
        raise ValueError("K и seed должны присутствовать в замороженной конфигурации")
    data_dir = data_dir.resolve()
    generated = generate_config(
        data_dir / "data_full.json", data_dir / "domains.json", config_path,
    )
    if generated != config:
        raise ValueError("Наборы классов не воспроизводятся из протокола")
    run = next(run for run in config["experiments"] if run["seed"] == seed)
    known = run["known_intents"][str(k)]
    core = run["known_intents"]["10"]
    near = config["near_oos_intents"]
    data = load_json(data_dir / "data_full.json")
    groups = prepare_subsets(data, known, near)
    expected_groups = (
        ("train", known, 100), ("val", known, 20),
        ("known_test", known, 30), ("near_oos_test", near, 30),
    )
    for group, labels, count in expected_groups:
        if Counter(row[1] for row in groups[group]) != Counter({label: count for label in labels}):
            raise ValueError(f"Неверный состав группы {group}")
    original_oos = groups["original_oos_test"]
    if len(original_oos) != 1000 or any(label != "oos" for _, label in original_oos):
        raise ValueError("Ожидалось 1000 исходных тестовых запросов с меткой oos")
    if any(not isinstance(text, str) or not text.strip() for rows in groups.values() for text, _ in rows):
        raise ValueError("В данных есть пустой или нестроковый текст")

    vectorizer, classifier, train_matrix = fit_model(groups["train"], config, seed)
    scored = {
        "val": score_queries(
            vectorizer, classifier, train_matrix, [row[0] for row in groups["val"]],
        )
    }
    target = config["target_known_validation_acceptance"]
    thresholds = {
        "no_reject": None,
        "confidence": select_threshold(scored["val"][1], target),
        "cosine": select_threshold(scored["val"][2], target),
    }
    # Оценка на тестовой выборке с фиксированными порогами.
    for group in ("known_test", "original_oos_test", "near_oos_test"):
        scored[group] = score_queries(
            vectorizer, classifier, train_matrix, [row[0] for row in groups[group]],
        )
    y_true = np.asarray([row[1] for row in groups["known_test"]])
    core_f1 = core_macro_f1(y_true, scored["known_test"][0], core)
    core_n = int(np.isin(y_true, core).sum())
    decisions, methods = {}, []
    for method, threshold in thresholds.items():
        score_index = 1 if method == "confidence" else 2
        accepted = {
            group: (
                np.ones(len(values[0]), dtype=bool) if threshold is None
                else accept_scores(values[score_index], threshold)
            )
            for group, values in scored.items()
        }
        decisions[method] = accepted
        metrics = evaluate_decisions(
            y_true, scored["known_test"][0], accepted["known_test"],
            accepted["original_oos_test"], accepted["near_oos_test"], known,
        )
        methods.append({
            "method": method, "threshold": threshold,
            "validation_n": len(groups["val"]),
            "validation_accepted": int(accepted["val"].sum()),
            "validation_acceptance": float(accepted["val"].mean()),
            **metrics, "macro_f1_core_no_reject": core_f1,
            "core_n": core_n,
        })

    source_splits = {
        "val": "val", "known_test": "test",
        "original_oos_test": "oos_test", "near_oos_test": "test",
    }
    source_indices = {
        group: [
            i for i, row in enumerate(data[split])
            if group == "original_oos_test" or row[1] in (near if group == "near_oos_test" else known)
        ]
        for group, split in source_splits.items()
    }
    predictions = []
    for group, (predicted, confidence, cosine) in scored.items():
        for i, row in enumerate(groups[group]):
            predictions.append({
                "группа": group, "исходное_разбиение": source_splits[group],
                "индекс_в_разбиении": source_indices[group][i],
                "истинная_метка": row[1], "прогноз": predicted[i],
                SCORE_COLUMNS["confidence"]: float(confidence[i]),
                SCORE_COLUMNS["cosine"]: float(cosine[i]),
                **{column: bool(decisions[method][group][i]) for method, column in DECISION_COLUMNS.items()},
            })
    signatures = {
        group: hashlib.sha256(json.dumps(groups[group], ensure_ascii=False).encode("utf-8")).hexdigest()
        for group in ("original_oos_test", "near_oos_test")
    }
    collisions = [
        {"known_train_subset_index": i, "near_test_source_index": source_indices["near_oos_test"][j],
         "known_label": train_row[1], "heldout_label": test_row[1]}
        for i, train_row in enumerate(groups["train"])
        for j, test_row in enumerate(groups["near_oos_test"]) if train_row[0] == test_row[0]
    ]
    result = {
        "k": k, "seed": seed, "known_intents": known, "core_intents": core,
        "near_oos_intents": near, "target_validation_acceptance": target,
        "decision_rule": "score >= threshold",
        "split_sizes": {name: len(rows) for name, rows in groups.items()},
        "evaluation_signatures": signatures,
        "known_train_near_test_exact_collisions": collisions, "methods": methods,
    }
    source_files = (Path(__file__), ROOT / "src/data_loader.py", ROOT / "src/generate_class_sets.py",
                    ROOT / "src/result_schema.py")
    provenance = {
        "configuration": config, "config_sha256": sha256(config_path),
        "data_sha256": {name: sha256(data_dir / name) for name in ("data_full.json", "domains.json")},
        "source_sha256": {path.name: sha256(path) for path in source_files},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        **{package: version(package) for package in ("numpy", "scipy", "scikit-learn", "pandas", "pytest")}},
        "training": {"train_matrix_shape": list(train_matrix.shape), "classifier_iterations": classifier.n_iter_.tolist(),
                     "vectorizer_params": vectorizer.get_params(), "classifier_params": classifier.get_params()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in (("metrics.json", result), ("provenance.json", provenance)):
        (output_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8",
        )
    with (output_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    return result


def write_metrics(runs, destination):
    """Запись метрик с русскими заголовками и неизменными идентификаторами методов."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(COLUMN_LABELS.values()))
        writer.writeheader()
        for run in sorted(runs, key=lambda item: (item["k"], item["seed"])):
            for metrics in run["methods"]:
                row = {"k": run["k"], "seed": run["seed"],
                       "target_validation_acceptance": run["target_validation_acceptance"], **metrics}
                writer.writerow({label: row[key] for key, label in COLUMN_LABELS.items()})


def write_matrix_metrics(runs, config, destination):
    """Сводная таблица только полной матрицы: девять запусков по три метода."""
    expected = {(k, seed) for k in config["k_values"] for seed in config["seeds"]}
    actual = [(run["k"], run["seed"]) for run in runs]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Неполная матрица или повторяющиеся пары K и seed")
    for run in runs:
        methods = [row["method"] for row in run["methods"]]
        if len(methods) != len(METHOD_NAMES) or set(methods) != METHOD_NAMES.keys():
            raise ValueError("В матрице нужны ровно три метода для каждой пары K и seed")
    write_metrics(runs, destination)


def run_matrix(config_path, data_dir, output_dir):
    """Полная матрица из конфигурации; сводка и рисунки только после всех прогонов."""
    config_path, output_dir = Path(config_path), Path(output_dir)
    if sha256(config_path) != FROZEN_CONFIG_SHA256:
        raise ValueError("SHA-256 конфигурации отличается от замороженного протокола")
    config = load_json(config_path.resolve())
    runs = []
    for k in config["k_values"]:
        for seed in config["seeds"]:
            run = run_experiment(config_path, data_dir, output_dir / f"runs/k{k}_seed{seed}", k, seed)
            runs.append(run)
            print(f"Выполнен K={k}, seed={seed}")
    if len({json.dumps(run["evaluation_signatures"], sort_keys=True) for run in runs}) != 1:
        raise ValueError("OOS-группы изменились между прогонами")
    write_matrix_metrics(runs, config, output_dir / "metrics.csv")
    figures = create_figures(output_dir)
    summary = {
        "config_sha256": FROZEN_CONFIG_SHA256, "runs": len(runs), "method_rows": sum(len(run["methods"]) for run in runs),
        "metrics_sha256": sha256(output_dir / "metrics.csv"),
        "figures_sha256": {path.name: sha256(path) for path in figures},
        "plot_source_sha256": sha256(ROOT / "src/plot_results.py"),
        "matplotlib_version": version("matplotlib"),
    }
    (output_dir / "matrix_provenance.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return runs


def main(reference_only=False):
    """Запуск одного эксперимента или полной матрицы из командной строки."""
    parser = argparse.ArgumentParser(description="Эксперименты с отказом от классификации на CLINC150")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True, help="Рабочий каталог вне results/")
    parser.set_defaults(k=REFERENCE_RUN[0], seed=REFERENCE_RUN[1], all=False)
    if not reference_only:
        parser.add_argument("--k", type=int)
        parser.add_argument("--seed", type=int)
        parser.add_argument("--all", action="store_true", help="Все пары K и seed, сводная таблица и три рисунка")
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to((ROOT / "results").resolve()):
        parser.error("--output-dir: укажите рабочий каталог вне опубликованных результатов (results/)")
    if args.all:
        run_matrix(args.config, args.data_dir, args.output_dir)
    else:
        run = run_experiment(args.config, args.data_dir, args.output_dir, args.k, args.seed)
        write_metrics([run], args.output_dir / "metrics.csv")
        print(f"Выполнен K={args.k}, seed={args.seed}. Результаты: {args.output_dir}")


if __name__ == "__main__":
    main()
