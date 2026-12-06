"""Графики по сводной таблице и оценкам запросов из одного запуска."""

import argparse
import csv
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.generate_class_sets import K_VALUES, SEEDS  # noqa: E402
from src.result_schema import COLUMN_LABELS, METHOD_NAMES, REFERENCE_RUN, SCORE_COLUMNS  # noqa: E402

K_LABEL = "Число поддерживаемых намерений (K)"
OOS_COLORS = {"original_oos_test": "tab:blue", "near_oos_test": "tab:orange"}


def acceptance_curve(scores, thresholds):
    """Доли запросов без отказа для каждого порога, включая равенство порогу."""
    ordered = np.sort(np.asarray(scores, dtype=float))
    return (len(ordered) - np.searchsorted(ordered, thresholds, side="left")) / len(ordered)


def plot_spread(ax, frame, metric, label, color):
    """Результаты отдельных запусков, среднее и выборочное стандартное отклонение."""
    for _, subset in frame.groupby("seed"):
        subset = subset.sort_values("k")
        ax.plot(subset["k"], subset[metric], color=color, alpha=0.22, linewidth=1)
    grouped = frame.groupby("k")[metric].agg(["mean", "std"])
    ax.errorbar(grouped.index, grouped["mean"], yerr=grouped["std"],
                label=label, color=color, marker="o", capsize=4, linewidth=2)


def read_matrix(metrics_path):
    """Чтение полной матрицы с проверкой всех сочетаний K, seed и метода."""
    with metrics_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(COLUMN_LABELS.values()):
            raise ValueError("Заголовки сводной таблицы не соответствуют текущей схеме")
        rows = []
        for record in reader:
            row: dict[str, int | float | str | None] = {
                key: float(record[label]) if record[label] else None
                for key, label in COLUMN_LABELS.items() if key not in ("k", "seed", "method")
            }
            row.update(k=int(record["K"]), seed=int(record["seed"]), method=record["Метод"])
            rows.append(row)
    ids = [(row["k"], row["seed"], row["method"]) for row in rows]
    expected = set(itertools.product(K_VALUES, SEEDS, METHOD_NAMES))
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError("Нужна полная матрица допустимых сочетаний K, seed и метода без повторов")
    return rows


def checked_reference(reference, rows, scores):
    """Сверка сводки, метрик и оценок запросов в точке выбранного порога."""
    if (reference["k"], reference["seed"]) != REFERENCE_RUN:
        raise ValueError("Для графика порогов нужен запуск K=10, seed=17")
    by_method = {item["method"]: item for item in reference["methods"]}
    if len(reference["methods"]) != len(METHOD_NAMES) or by_method.keys() != METHOD_NAMES.keys():
        raise ValueError("В метриках опорного запуска должны быть три метода без повторов")
    for row in rows:
        if (row["k"], row["seed"]) != REFERENCE_RUN:
            continue
        expected = {**by_method[row["method"]], "k": reference["k"], "seed": reference["seed"],
                    "target_validation_acceptance": reference["target_validation_acceptance"]}
        if row != expected:
            raise ValueError("Метрики запуска K=10, seed=17 не совпадают со сводной таблицей")

    for method, field in SCORE_COLUMNS.items():
        metrics = by_method[method]
        threshold = metrics["threshold"]
        for group, total, accepted in (
            ("val", "validation_n", metrics["validation_accepted"]),
            ("known_test", "known_n", metrics["known_n"] - metrics["known_rejected"]),
            ("original_oos_test", "original_oos_n", metrics["original_oos_accepted"]),
            ("near_oos_test", "near_oos_n", metrics["near_oos_accepted"]),
        ):
            values = scores.loc[scores["группа"] == group, field].to_numpy()
            if (len(values) != metrics[total] or not np.isfinite(values).all()
                    or int((values >= threshold).sum()) != accepted):
                raise ValueError("Оценки запросов не совпадают со счётчиками у выбранного порога")
    return by_method


def create_figures(results_dir):
    """Три рисунка по сохранённым результатам полной матрицы, без обучения."""
    results_dir = Path(results_dir).resolve()
    if results_dir.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("Для построения графиков укажите рабочий каталог вне опубликованных results/")
    rows = read_matrix(results_dir / "metrics.csv")
    k, seed = REFERENCE_RUN
    reference_run_dir = results_dir / "runs" / f"k{k}_seed{seed}"
    reference = json.loads((reference_run_dir / "metrics.json").read_text(encoding="utf-8"))

    os.environ.setdefault("MPLCONFIGDIR", str(results_dir / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    frame = pd.DataFrame(rows)
    scores = pd.read_csv(reference_run_dir / "predictions.csv", encoding="utf-8-sig",
                         converters={field: float for field in SCORE_COLUMNS.values()})
    reference_methods = checked_reference(reference, rows, scores)
    output_dir = results_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, method in zip(axes, SCORE_COLUMNS, strict=True):
        selected = frame[frame["method"] == method].copy()
        for metric, label, color in (
            ("far_original_oos", "Исходные OOS", OOS_COLORS["original_oos_test"]),
            ("far_near_oos", "Тематически близкие OOS", OOS_COLORS["near_oos_test"]),
        ):
            selected[metric] *= 100
            plot_spread(ax, selected, metric, label, color)
        ax.axhline(100, color="gray", linestyle=":", label="Модель без отказа (FAR = 100%)")
        ax.set(title=METHOD_NAMES[method], xlabel=K_LABEL, xticks=K_VALUES, ylim=(0, 105))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Доля OOS-запросов без отказа (FAR), %")
    fig.suptitle("Зависимость FAR от числа поддерживаемых намерений", y=0.97)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=3, frameon=False)
    fig.text(0.5, 0.024, "FRR на валидации ≤ 5%. Среднее ± стандартное отклонение по трём запускам.",
             ha="center", fontsize=9.5)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.22, wspace=0.12)
    far_path = output_dir / "far_by_k.png"
    fig.savefig(far_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.1))
    baseline = frame[frame["method"] == "no_reject"]
    plot_spread(ax, baseline, "macro_f1_no_reject", "Все поддерживаемые классы", "tab:blue")
    plot_spread(ax, baseline, "macro_f1_core_no_reject", "Исходные 10 классов", "tab:green")
    minimum = min(baseline["macro_f1_no_reject"].min(), baseline["macro_f1_core_no_reject"].min())
    ax.set(xlabel=K_LABEL, ylabel="Macro-F1", xticks=K_VALUES,
           ylim=(max(0, minimum - 0.035), 1.005))
    ax.grid(alpha=0.2)
    fig.suptitle("Качество классификации при увеличении числа намерений", y=0.97)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=2, frameon=False)
    fig.text(0.5, 0.024,
             "Без отказа от классификации. Среднее ± стандартное отклонение по трём запускам.",
             ha="center", fontsize=9.5)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.90, bottom=0.23)
    f1_path = output_dir / "macro_f1_by_k.png"
    fig.savefig(f1_path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.65), sharey=True)
    for ax, (method, field) in zip(axes, SCORE_COLUMNS.items(), strict=True):
        threshold = reference_methods[method]["threshold"]
        thresholds = np.unique(np.r_[0.0, 1.0, threshold, scores[field].to_numpy()])
        for group, label, color, reject in (
            ("original_oos_test", "FAR — исходные OOS", OOS_COLORS["original_oos_test"], False),
            ("near_oos_test", "FAR — тематически близкие OOS", OOS_COLORS["near_oos_test"], False),
            ("known_test", "FRR — тестовая выборка", "tab:red", True),
            ("val", "FRR — валидационная выборка", "gray", True),
        ):
            rates = acceptance_curve(scores.loc[scores["группа"] == group, field], thresholds)
            ax.plot(thresholds, 100 * (1 - rates if reject else rates), label=label,
                    color=color, linestyle="--" if group == "val" else "-", drawstyle="steps-pre")
        threshold_text = f"{threshold:.3f}".replace(".", ",")
        marker = ax.axvline(threshold, color="black", linestyle=":")
        ax.axhline(5, color="gray", linewidth=0.7, alpha=0.5)
        ax.set_title(METHOD_NAMES[method], pad=30)
        ax.set(xlabel="Значение порога", xlim=(0, 1), ylim=(0, 101))
        ax.grid(alpha=0.2)
        ax.legend([marker], [f"Выбранный порог: {threshold_text}"], frameon=False,
                  loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=10)
    axes[0].annotate("5 %", xy=(0.975, 5), xycoords=axes[0].get_yaxis_transform(),
                     xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
                     fontsize=9, color="dimgray")
    axes[0].set_ylabel("Доля ошибок (FAR и FRR), %")
    fig.suptitle("Зависимость FAR и FRR от порога отказа", y=0.97)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=2, frameon=False)
    fig.text(0.5, 0.024, "K = 10, seed = 17. Пороги выбраны при FRR на валидации ≤ 5%.",
             ha="center", fontsize=9.5)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.80, bottom=0.25, wspace=0.12)
    tradeoff_path = output_dir / "rejection_tradeoff.png"
    fig.savefig(tradeoff_path, dpi=160)
    plt.close(fig)
    return far_path, f1_path, tradeoff_path


def main():
    """Перестроение графиков без обучения по сохранённому каталогу матрицы."""
    parser = argparse.ArgumentParser(description="Три графика результатов CLINC150")
    parser.add_argument("--results-dir", type=Path, required=True, help="Рабочий каталог полной матрицы")
    args = parser.parse_args()
    try:
        create_figures(args.results_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
