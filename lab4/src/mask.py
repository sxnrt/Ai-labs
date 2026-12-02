import json
from pathlib import Path
from typing import Any


def mask_entities(text: str, entities: list[dict[str, Any]]) -> str:
    """Заменяет сущности маркерами [КЛАСС] справа налево с обработкой перекрытий."""
    if not entities or not text:
        return text

    valid: list[dict[str, Any]] = []
    for ent in entities:
        start = int(ent["start"])
        end = int(ent["end"])
        label = str(ent["label"])
        start = max(0, min(start, len(text)))
        end = max(start, min(end, len(text)))
        if end > start:
            valid.append({"start": start, "end": end, "label": label})

    if not valid:
        return text

    valid.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))

    merged: list[dict[str, Any]] = [dict(valid[0])]
    for cur in valid[1:]:
        prev = merged[-1]
        if cur["start"] <= prev["end"]:
            if cur["end"] > prev["end"]:
                prev["end"] = cur["end"]
                prev["label"] = cur["label"]
        else:
            merged.append(dict(cur))

    result = text
    for ent in sorted(merged, key=lambda x: x["start"], reverse=True):
        marker = f"[{ent['label']}]"
        result = result[: ent["start"]] + marker + result[ent["end"] :]

    return result


def build_synthetic_masking_examples() -> list[dict[str, Any]]:
    """Формирует только синтетические примеры до и после маскирования."""
    raw_examples = [
        {
            "id": "synth_mask_01",
            "case": "Базовый набор сущностей и замена справа налево",
            "text": "Пациент Иванов Иван Иванович, возраст 87 лет, адрес г. Петрозаводск, тел. +7 900 123-45-67.",
            "entities": [
                {"start": 8, "end": 28, "label": "ИМЯ"},
                {"start": 38, "end": 44, "label": "ВОЗРАСТ"},
                {"start": 53, "end": 68, "label": "МЕСТО"},
                {"start": 75, "end": 91, "label": "ТЕЛЕФОН"},
            ],
        },
        {
            "id": "synth_mask_02",
            "case": "Перекрывающиеся диапазоны сущностей",
            "text": "Полис: полис 1234 567890, почта patient.test@example.org.",
            "entities": [
                {"start": 7, "end": 25, "label": "ИДЕНТИФИКАТОР"},
                {"start": 13, "end": 25, "label": "ИДЕНТИФИКАТОР"},
                {"start": 33, "end": 57, "label": "ПОЧТА"},
            ],
        },
        {
            "id": "synth_mask_03",
            "case": "Отрицательный пример без ПДн с клиническими числами",
            "text": "Температура 38.5, АД 120/80, объём жидкости 0 мл.",
            "entities": [],
        },
    ]

    output: list[dict[str, Any]] = []
    for ex in raw_examples:
        masked = mask_entities(ex["text"], ex["entities"])
        output.append({
            "id": ex["id"],
            "case": ex["case"],
            "before": ex["text"],
            "entities": ex["entities"],
            "after": masked,
        })
    return output


def save_synthetic_examples(out_path: Path = Path("artifacts/masked_samples.json")) -> list[dict[str, Any]]:
    examples = build_synthetic_masking_examples()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    return examples


if __name__ == "__main__":
    samples = save_synthetic_examples()
    print(json.dumps(samples, ensure_ascii=False, indent=2))
    
    
ROOT_DIR = Path(__file__).resolve().parents[1]


def save_synthetic_examples(out_path: Path = ROOT_DIR / "artifacts/masked_samples.json") -> list[dict[str, Any]]:
    examples = build_synthetic_masking_examples()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    return examples


if __name__ == "__main__":
    samples = save_synthetic_examples()
    print(json.dumps(samples, ensure_ascii=False, indent=2))