"""Сравнение RuBERT, правил и их объединения на одной схеме классов."""

import argparse
import json
from pathlib import Path
from typing import Any

from baselines import load_jsonl, predict_regex_entities
from evaluate import RUBERT_DIR, predict_rubert_spans, strict_entity_metrics
from generate_data import SCHEMA_CLASSES
from mask import mask_entities


def span_key(span: dict[str, Any]) -> tuple[int, int, str]:
    return span["start"], span["end"], span["label"]


def covered_characters(spans: list[dict[str, Any]]) -> set[int]:
    return {index for span in spans for index in range(span["start"], span["end"])}


def merge_predictions(
    model_spans: list[dict[str, Any]], rule_spans: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Убирает точные дубли; пересечения сохраняет до этапа маскирования."""
    keys = sorted({span_key(span) for span in model_spans + rule_spans})
    return [{"start": start, "end": end, "label": label} for start, end, label in keys]


def challenge_records() -> list[dict[str, Any]]:
    """Отдельная синтетическая проверка форматов контактов и ложных совпадений."""
    cases = [
        ("Резервная почта для уведомлений: notice+01@example.org.", [("notice+01@example.org", "ПОЧТА")]),
        ("Для обратной связи указан адрес med.team-2@example.net.", [("med.team-2@example.net", "ПОЧТА")]),
        ("Ответ по заявке направить на case_07@example.com.", [("case_07@example.com", "ПОЧТА")]),
        ("Запрошена сверка: полис 0000 000001.", [("полис 0000 000001", "ИДЕНТИФИКАТОР")]),
        ("В направлении указан паспорт 00 00 000010.", [("паспорт 00 00 000010", "ИДЕНТИФИКАТОР")]),
        ("В архив внесли № карты 000042.", [("№ карты 000042", "ИДЕНТИФИКАТОР")]),
        ("Номер для обратного звонка: +7-000-123-45-67.", [("+7-000-123-45-67", "ТЕЛЕФОН")]),
        ("Повторную запись согласовать по номеру 8 000 100 20 30.", [("8 000 100 20 30", "ТЕЛЕФОН")]),
        ("Код режима симулятора 8 000 000 00 01. Настройки восстановлены.", []),
        ("В диагностическом журнале код блока 8-000-000-00-02.", []),
        ("Регистрация серии реагента 8 000 000 00 03 завершена.", []),
        ("Температура 38.5, давление 120/80, назначено 500 мг.", []),
    ]
    records = []
    for index, (text, fragments) in enumerate(cases, start=1):
        entities = []
        for fragment, label in fragments:
            start = text.index(fragment)
            entities.append({"start": start, "end": start + len(fragment), "label": label})
        records.append({"id": f"challenge_{index:02}", "text": text, "entities": entities})
    return records


def compare(
    records: list[dict[str, Any]], model: list[list[dict[str, Any]]], *, save_masks: bool = False
) -> dict[str, Any]:
    rules = [predict_regex_entities(record["text"]) for record in records]
    combined = [merge_predictions(m, r) for m, r in zip(model, rules, strict=True)]
    scores = {
        name: strict_entity_metrics(records, predictions, set(SCHEMA_CLASSES))
        for name, predictions in {"rubert": model, "regex": rules, "hybrid": combined}.items()
    }

    added_tp = []
    added_fp = []
    masked_examples = []
    extra_gold_characters = 0
    extra_other_characters = 0
    for record, model_spans, hybrid_spans in zip(records, model, combined, strict=True):
        gold = {span_key(span) for span in record["entities"]}
        new_coverage = covered_characters(hybrid_spans) - covered_characters(model_spans)
        gold_coverage = covered_characters(record["entities"])
        extra_gold_characters += len(new_coverage & gold_coverage)
        extra_other_characters += len(new_coverage - gold_coverage)
        added = {span_key(span) for span in hybrid_spans} - {span_key(span) for span in model_spans}
        if added and save_masks:
            masked_examples.append({
                "id": record["id"],
                "before": record["text"],
                "rubert_masked": mask_entities(record["text"], model_spans),
                "hybrid_masked": mask_entities(record["text"], hybrid_spans),
            })
        for start, end, label in sorted(added):
            destination = added_tp if (start, end, label) in gold else added_fp
            destination.append({
                "id": record["id"],
                "start": start,
                "end": end,
                "label": label,
                "text": record["text"][start:end],
            })
    return {
        "records": len(records),
        "scores": scores,
        "hybrid_vs_rubert": {
            "added_tp": added_tp,
            "added_fp": added_fp,
            "delta_fp": len(added_fp),
            "delta_fn": scores["hybrid"]["total_fn"] - scores["rubert"]["total_fn"],
            "delta_recall_pp": round(100 * (scores["hybrid"]["micro_recall"] - scores["rubert"]["micro_recall"]), 2),
            "delta_fp_by_class": {
                label: scores["hybrid"]["per_class"][label]["fp"] - scores["rubert"]["per_class"][label]["fp"]
                for label in SCHEMA_CLASSES
            },
            "extra_masked_gold_characters": extra_gold_characters,
            "extra_masked_outside_gold_characters": extra_other_characters,
            "masked_examples": masked_examples,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=RUBERT_DIR)
    parser.add_argument("--test-file", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/hybrid_eval.json"))
    args = parser.parse_args()
    test = load_jsonl(args.test_file)
    challenge = challenge_records()
    model_predictions = predict_rubert_spans(test + challenge, args.model_dir)
    summary = {
        "model_dir": str(args.model_dir),
        "merge": "union of (start, end, label) before masking",
        "test": compare(test, model_predictions[:len(test)]),
        "challenge": compare(challenge, model_predictions[len(test):], save_masks=True),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
