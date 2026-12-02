import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import load_jsonl
from evaluate import strict_entity_metrics
from mask import mask_entities
from train_rubert import LABELS, align_bio_with_subwords


class DummyTokenizer:
    """Простой заглушечный токенизатор для проверки выравнивания меток без скачивания весов."""

    unk_token_id = 1

    def __call__(self, text: str, truncation: bool = True, max_length: int = 128, return_offsets_mapping: bool = True):
        # Разбиваем по словам, сохраняя символьные смещения
        offsets = [(0, 0)]  # [CLS]
        input_ids = [101]
        word_ids = [None]
        wid = 0
        i = 0
        n = len(text)
        while i < n:
            if text[i].isspace():
                i += 1
                continue
            j = i
            while j < n and not text[j].isspace():
                j += 1
            # Делим длинные слова на два подтокена для проверки хвоста слова
            mid = i + (j - i) // 2 if (j - i) >= 6 else j
            offsets.append((i, mid))
            input_ids.append(1000 + wid)
            word_ids.append(wid)
            if mid < j:
                offsets.append((mid, j))
                input_ids.append(2000 + wid)
                word_ids.append(wid)
            wid += 1
            i = j
        offsets.append((0, 0))  # [SEP]
        input_ids.append(102)
        word_ids.append(None)

        class Enc(dict):
            def word_ids(self_inner):
                return word_ids

        return Enc({"input_ids": input_ids, "offset_mapping": offsets})


def test_spans_and_non_overlapping_in_dataset():
    records = load_jsonl(ROOT / "data/test.jsonl")
    assert len(records) > 0
    for rec in records:
        text = rec["text"]
        ents = sorted(rec["entities"], key=lambda e: e["start"])
        prev_end = -1
        for ent in ents:
            assert 0 <= ent["start"] < ent["end"] <= len(text)
            assert ent["start"] >= prev_end
            assert len(text[ent["start"] : ent["end"]]) > 0
            prev_end = ent["end"]


def test_subword_alignment_special_tokens_and_length():
    tok = DummyTokenizer()
    text = "Пациент Иванов обратился."
    ents = [{"start": 8, "end": 14, "label": "ИМЯ"}]
    enc = align_bio_with_subwords(text, ents, tok, strategy="I")
    assert len(enc["labels"]) == len(enc["input_ids"])
    assert enc["labels"][0] == -100
    assert enc["labels"][-1] == -100
    assert all(lbl in (-100, *range(len(LABELS))) for lbl in enc["labels"])


def test_manual_tp_fp_fn_calculation():
    records = [
        {
            "text": "Иван 12.03.2026",
            "entities": [
                {"start": 0, "end": 4, "label": "ИМЯ"},
                {"start": 5, "end": 15, "label": "ДАТА"},
            ],
        }
    ]
    preds = [
        [
            {"start": 0, "end": 4, "label": "ИМЯ"},     # TP = 1
            {"start": 5, "end": 10, "label": "ДАТА"},    # FP = 1, FN = 1 для gold ДАТА
            {"start": 11, "end": 15, "label": "ВОЗРАСТ"},# отфильтруется, т.к. класса нет в gold
        ]
    ]
    metrics = strict_entity_metrics(records, preds)
    assert metrics["per_class"]["ИМЯ"]["tp"] == 1
    assert metrics["per_class"]["ДАТА"]["fn"] == 1
    assert metrics["per_class"]["ДАТА"]["fp"] == 1
    assert metrics["micro_f1"] == 0.5

def test_masking_right_to_left_and_overlaps():
    text = "Пациент Иванов, тел. +7 900 123-45-67."
    ents = [
        {"start": 8, "end": 14, "label": "ИМЯ"},
        {"start": 21, "end": 37, "label": "ТЕЛЕФОН"},
        {"start": 25, "end": 37, "label": "ТЕЛЕФОН"},  # перекрытие
    ]
    masked = mask_entities(text, ents)
    assert "Иванов" not in masked
    assert "+7 900 123-45-67" not in masked
    assert "[ИМЯ]" in masked
    assert "[ТЕЛЕФОН]" in masked
    assert masked.startswith("Пациент [ИМЯ], тел. [ТЕЛЕФОН].")