"""Схема сводной таблицы и идентификаторы методов."""

REFERENCE_RUN = (10, 17)
METHOD_NAMES = {
    "no_reject": "Базовая модель без отказа",
    "confidence": "Порог уверенности",
    "cosine": "Порог косинусного сходства",
}
COLUMN_LABELS = {
    "k": "K",
    "seed": "seed",
    "method": "Метод",
    "threshold": "Порог",
    "target_validation_acceptance": "Целевая доля запросов без отказа на валидации",
    "validation_n": "Число поддерживаемых запросов на валидации",
    "validation_accepted": "Число запросов без отказа на валидации",
    "validation_acceptance": "Доля запросов без отказа на валидации",
    "accuracy_no_reject": "Accuracy без отказа",
    "macro_f1_no_reject": "Macro-F1 всех поддерживаемых классов без отказа",
    "macro_f1_core_no_reject": "Macro-F1 исходных 10 классов без отказа",
    "core_n": "Число тестовых запросов исходных 10 классов",
    "known_n": "Число поддерживаемых тестовых запросов",
    "known_rejected": "Число ошибочных отказов",
    "known_correct_accepted": "Число верно классифицированных запросов без отказа",
    "frr": "FRR на тестовой выборке",
    "correct_routing_rate": "Доля верно классифицированных запросов без отказа",
    "original_oos_n": "Число исходных OOS-запросов",
    "original_oos_accepted": "Число исходных OOS-запросов без отказа",
    "far_original_oos": "FAR исходных OOS",
    "near_oos_n": "Число тематически близких OOS-запросов",
    "near_oos_accepted": "Число тематически близких OOS-запросов без отказа",
    "far_near_oos": "FAR тематически близких OOS",
}

# Имена полей в подробном CSV сохранены для чтения уже записанных прогнозов.
SCORE_COLUMNS = {"confidence": "максимальная_вероятность", "cosine": "максимальное_cosine"}
DECISION_COLUMNS = {
    "no_reject": "принят_без_отказа",
    "confidence": "принят_confidence",
    "cosine": "принят_cosine",
}
