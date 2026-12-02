import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

SEED = 42
SCHEMA_CLASSES = [
    "ИМЯ",
    "ДАТА",
    "ТЕЛЕФОН",
    "ПОЧТА",
    "ИДЕНТИФИКАТОР",
    "МЕСТО",
    "ОРГАНИЗАЦИЯ",
    "ВОЗРАСТ",
]

# Варианты сущностей (включая инициалы, дефисы, склонения и разные форматы)
NAMES = [
    "Иванов Иван Иванович",
    "Иванова Ивана Ивановича",
    "Смирнова Анна Сергеевна",
    "Смирновой Анны Сергеевны",
    "Петров-Водкин А.В.",
    "Петрова-Водкина А.В.",
    "Сидорова Е. П.",
    "Сидоровой Е. П.",
    "Мамедов Тимур оглы",
    "Мамедова Тимура оглы",
]

DATES = [
    "12.03.2026",
    "05/11/1984",
    "2025-09-01",
    "14 января 2026 г.",
    "03.04.26",
]

PHONES = [
    "+7 900 123-45-67",
    "8(921)555-01-99",
    "+79110002233",
    "8 814 277-11-22",
]

EMAILS = [
    "patient.test@example.org",
    "ivanov_84@mail.example.ru",
    "med-doc@clinic.test",
    "info@hospital.example.org",
]

IDS = [
    "полис 1234 567890",
    "СНИЛС 112-233-445 95",
    "паспорт 86 12 345678",
    "№ карты 994812",
]

LOCATIONS = [
    "г. Петрозаводск",
    "Республика Карелия, г. Кондопога",
    "ул. Ленина, д. 15, кв. 4",
    "пос. Шуя",
]

ORGS = [
    "ГБУЗ «Учебная больница»",
    "ООО «МедЦентр Плюс»",
    "Республиканская больница им. В.А. Баранова",
    "Поликлиника №2",
]

AGES = [
    "87 лет",
    "34 года",
    "21 год",
    "5 месяцев",
    "62 лет",
]

# Шаблоны сгруппированы по group_id, чтобы близкие формулировки не попадали в разные сплиты
TEMPLATES: list[tuple[str, str]] = [
    ("grp_01", "Пациент {NAME}, возраст {AGE}, проживающий по адресу {LOC}, обратился в {ORG} {DATE}."),
    ("grp_02", "Выписка из {ORG} от {DATE}. Пациент {NAME} ({AGE}). Тел.: {PHONE}, почта {EMAIL}."),
    ("grp_03", "Направление выдано: {NAME}, {IDS}. Дата осмотра: {DATE}. Учреждение: {ORG}."),
    ("grp_04", "Со слов пациента ({NAME}, {AGE}), адрес: {LOC}. Контакт: {PHONE}, документ: {IDS}."),
    ("grp_05", "Приём в {ORG}. ФИО: {NAME}. Возраст: {AGE}. Документ: {IDS}. E-mail: {EMAIL}."),
    ("grp_06", "Дата обращения {DATE}. {NAME} ({AGE}) направлен из {LOC} в {ORG}. Телефон {PHONE}."),
]

# Отрицательные примеры без ПДн (с клиническими терминами и неоднозначными числами)
NEGATIVE_TEMPLATES: list[tuple[str, str]] = [
    ("neg_a", "Пациент предъявляет жалобы на повышение температуры до 38.5 градусов в течение 3 дней."),
    ("neg_b", "Назначен приём препарата по 500 мг 2 раза в сутки после еды курсом 10 дней."),
    ("neg_c", "По данным ЭКГ: ритм синусовый, ЧСС 78 уд/мин, электрическая ось сердца не отклонена."),
    ("neg_d", "В общем анализе крови гемоглобин 135 г/л, лейкоциты 6.4, СОЭ 12 мм/ч."),
    ("neg_e", "Рекомендована повторная явка через 14 дней для контроля АД (целевой уровень 120/80)."),
    ("neg_f", "Пальпация живота безболезненная во всех отделах. Симптом Пастернацкого отрицательный."),
    ("neg_g", "КТ грудной клетки без очаговых и инфильтративных изменений, объём жидкости 0 мл."),
]

PLACEHOLDER_TO_CLASS = {
    "NAME": "ИМЯ",
    "AGE": "ВОЗРАСТ",
    "LOC": "МЕСТО",
    "ORG": "ОРГАНИЗАЦИЯ",
    "DATE": "ДАТА",
    "PHONE": "ТЕЛЕФОН",
    "EMAIL": "ПОЧТА",
    "IDS": "ИДЕНТИФИКАТОР",
}

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
PLACEHOLDER_RE = re.compile(r"\{(NAME|AGE|LOC|ORG|DATE|PHONE|EMAIL|IDS)\}")


def word_tokens_and_bio(text: str, entities: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Строит простую токенизацию по словам/пунктуации и BIO-метки для проверки."""
    tokens: list[str] = []
    bio_labels: list[str] = []

    for match in TOKEN_RE.finditer(text):
        tok = match.group(0)
        t_start, t_end = match.span()
        label = "O"
        for ent in entities:
            if t_start >= ent["start"] and t_end <= ent["end"]:
                label = f"B-{ent['label']}" if t_start == ent["start"] else f"I-{ent['label']}"
                break
        tokens.append(tok)
        bio_labels.append(label)

    return {"tokens": tokens, "bio_labels": bio_labels}


def render_record(record_id: str, group_id: str, template: str, rng: random.Random) -> dict[str, Any]:
    pools = {
        "NAME": NAMES,
        "AGE": AGES,
        "LOC": LOCATIONS,
        "ORG": ORGS,
        "DATE": DATES,
        "PHONE": PHONES,
        "EMAIL": EMAILS,
        "IDS": IDS,
    }

    text = template
    entities: list[dict[str, Any]] = []

    while True:
        match = PLACEHOLDER_RE.search(text)
        if not match:
            break
        key = match.group(1)
        value = rng.choice(pools[key])
        start, end = match.span()
        text = text[:start] + value + text[end:]

        delta = len(value) - (end - start)
        for ent in entities:
            if ent["start"] >= end:
                ent["start"] += delta
                ent["end"] += delta

        entities.append({
            "start": start,
            "end": start + len(value),
            "label": PLACEHOLDER_TO_CLASS[key],
        })

    entities.sort(key=lambda item: item["start"])
    bio_info = word_tokens_and_bio(text, entities)

    return {
        "id": record_id,
        "group_id": group_id,
        "text": text,
        "entities": entities,
        "tokens": bio_info["tokens"],
        "bio_labels": bio_info["bio_labels"],
    }


def validate_record(record: dict[str, Any]) -> None:
    text = record["text"]
    entities = record["entities"]
    assert isinstance(text, str) and len(text) > 0, "Пустой текст записи"
    assert len(record["tokens"]) == len(record["bio_labels"]), "Несовпадение длины токенов и BIO-меток"

    prev_end = -1
    for ent in entities:
        start, end, label = ent["start"], ent["end"], ent["label"]
        assert label in SCHEMA_CLASSES, f"Неизвестный класс сущности: {label}"
        assert 0 <= start < end <= len(text), f"Выход за границы строки: {(start, end)} для длины {len(text)}"
        assert start >= prev_end, f"Пересечение сущностей: prev_end={prev_end}, start={start}"
        assert text[start:end].strip() != "", "Пустая или пробельная сущность"
        prev_end = end


def generate_dataset(seed: int = SEED, out_dir: str = "data") -> dict[str, Any]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    # 25 записей на каждый из 6 позитивных шаблонов = 150 записей (по >= 25 сущностей каждого класса)
    idx = 0
    for group_id, template in TEMPLATES:
        for _ in range(25):
            idx += 1
            rec = render_record(f"pos_{idx:03d}", group_id, template, rng)
            validate_record(rec)
            records.append(rec)

    # 42 отрицательные записи (по 6 на каждую из 7 групп)
    for i in range(42):
        idx += 1
        group_id, template = NEGATIVE_TEMPLATES[i % len(NEGATIVE_TEMPLATES)]
        rec = {
            "id": f"neg_{idx:03d}",
            "group_id": group_id,
            "text": template,
            "entities": [],
            "tokens": word_tokens_and_bio(template, [])["tokens"],
            "bio_labels": word_tokens_and_bio(template, [])["bio_labels"],
        }
        validate_record(rec)
        records.append(rec)

    rng.shuffle(records)

    # Разделение по group_id без утечки шаблонов между выборками
    train_groups = {"grp_01", "grp_02", "grp_03", "grp_04", "neg_a", "neg_b", "neg_c", "neg_d"}
    val_groups = {"grp_05", "neg_e", "neg_f"}
    test_groups = {"grp_06", "neg_g"}

    splits = {
        "train": [r for r in records if r["group_id"] in train_groups],
        "val": [r for r in records if r["group_id"] in val_groups],
        "test": [r for r in records if r["group_id"] in test_groups],
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for split_name, split_records in splits.items():
        file_path = out_path / f"{split_name}.jsonl"
        with file_path.open("w", encoding="utf-8") as f:
            for item in split_records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    class_counts = Counter(
        ent["label"] for r in records for ent in r["entities"]
    )
    negative_count = sum(1 for r in records if len(r["entities"]) == 0)

    metadata = {
        "seed": seed,
        "total_records": len(records),
        "negative_records": negative_count,
        "splits": {k: len(v) for k, v in splits.items()},
        "class_counts": dict(class_counts),
        "templates": [{"group_id": g, "template": t} for g, t in TEMPLATES],
        "negative_templates": [{"group_id": g, "template": t} for g, t in NEGATIVE_TEMPLATES],
    }
    (out_path / "manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    meta = generate_dataset()
    print(json.dumps(meta, ensure_ascii=False, indent=2))