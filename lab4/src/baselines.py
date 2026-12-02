import json
import re
from pathlib import Path
from typing import Any

import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from transformers import AutoModelForTokenClassification, AutoTokenizer

SCIBERT_MODEL = "allenai/scibert_scivocab_uncased"

REGEX_PATTERNS = {
    "ПОЧТА": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "ТЕЛЕФОН": re.compile(r"(?:\+7|8)[\s\-\(]?\d{3}[\s\-\)]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"),
    "ИДЕНТИФИКАТОР": re.compile(
        r"(?:полис\s+\d{4}\s+\d{6}|СНИЛС\s+\d{3}-\d{3}-\d{3}\s+\d{2}|паспорт\s+\d{2}\s+\d{2}\s+\d{6}|№\s*карты\s+\d+)",
        re.IGNORECASE,
    ),
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def predict_regex_entities(text: str) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for label, pattern in REGEX_PATTERNS.items():
        for m in pattern.finditer(text):
            spans.append({"start": m.start(), "end": m.end(), "label": label})
    spans.sort(key=lambda x: (x["start"], x["end"]))

    # Убираем пересечения (оставляем более длинный матч)
    filtered: list[dict[str, Any]] = []
    for sp in spans:
        if not filtered or sp["start"] >= filtered[-1]["end"]:
            filtered.append(sp)
        elif (sp["end"] - sp["start"]) > (filtered[-1]["end"] - filtered[-1]["start"]):
            filtered[-1] = sp
    return filtered


def spans_to_token_bio(tokens: list[str], text: str, entities: list[dict[str, Any]]) -> list[str]:
    """Переводит символьные спаны в BIO-метки поверх списка слов/пунктуации."""
    bio = ["O"] * len(tokens)
    cursor = 0
    token_spans: list[tuple[int, int]] = []
    for tok in tokens:
        idx = text.find(tok, cursor)
        if idx == -1:
            idx = cursor
        token_spans.append((idx, idx + len(tok)))
        cursor = idx + len(tok)

    for ent in entities:
        for i, (t_start, t_end) in enumerate(token_spans):
            if t_end <= t_start:
                continue
            if t_start >= ent["start"] and t_end <= ent["end"]:
                bio[i] = f"B-{ent['label']}" if t_start == ent["start"] else f"I-{ent['label']}"
    return bio


def evaluate_regex(records: list[dict[str, Any]]) -> dict[str, Any]:
    covered_classes = set(REGEX_PATTERNS.keys())
    y_true: list[list[str]] = []
    y_pred: list[list[str]] = []
    fn_by_class = {cls: 0 for cls in covered_classes}
    fp_by_class = {cls: 0 for cls in covered_classes}
    tp_by_class = {cls: 0 for cls in covered_classes}

    for rec in records:
        text = rec["text"]
        tokens = rec["tokens"]
        gold_ents = [e for e in rec["entities"] if e["label"] in covered_classes]
        pred_ents = predict_regex_entities(text)

        y_true.append(spans_to_token_bio(tokens, text, gold_ents))
        y_pred.append(spans_to_token_bio(tokens, text, pred_ents))

        gold_set = {(e["start"], e["end"], e["label"]) for e in gold_ents}
        pred_set = {(e["start"], e["end"], e["label"]) for e in pred_ents}

        for _, _, lbl in gold_set - pred_set:
            fn_by_class[lbl] += 1
        for _, _, lbl in pred_set - gold_set:
            fp_by_class[lbl] += 1
        for _, _, lbl in gold_set & pred_set:
            tp_by_class[lbl] += 1

    return {
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "tp_by_class": tp_by_class,
        "fp_by_class": fp_by_class,
        "fn_by_class": fn_by_class,
        "report": classification_report(y_true, y_pred, digits=4),
    }


def probe_scibert(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Проверяет токенизацию и базовый прогон SciBERT на русском тексте."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(SCIBERT_MODEL)
    model = AutoModelForTokenClassification.from_pretrained(SCIBERT_MODEL, num_labels=2).to(device)
    model.eval()

    sample = records[0]["text"]
    enc = tokenizer(sample, return_tensors="pt").to(device)
    unk_id = tokenizer.unk_token_id
    token_ids = enc["input_ids"][0].tolist()
    unk_count = sum(1 for tid in token_ids if tid == unk_id)
    decoded_tokens = tokenizer.convert_ids_to_tokens(token_ids)

    with torch.no_grad():
        logits = model(**enc).logits

    return {
        "model": SCIBERT_MODEL,
        "device": device,
        "sample_text": sample,
        "num_subtokens": len(token_ids),
        "unk_token_count": unk_count,
        "sample_subtokens_head": decoded_tokens[:15],
        "logits_shape": list(logits.shape),
    }


if __name__ == "__main__":
    test_records = load_jsonl("data/test.jsonl")
    regex_res = evaluate_regex(test_records)
    print("=== REGEX BASELINE (TEST) ===")
    print(f"P={regex_res['precision']:.4f}, R={regex_res['recall']:.4f}, F1={regex_res['f1']:.4f}")
    print("FN by class:", regex_res["fn_by_class"])
    print(regex_res["report"])

    print("=== SCIBERT PROBE ===")
    sci_res = probe_scibert(test_records)
    print(json.dumps(sci_res, ensure_ascii=False, indent=2))