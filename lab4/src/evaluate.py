import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from seqeval.metrics import f1_score as seq_f1
from seqeval.metrics import precision_score as seq_p
from seqeval.metrics import recall_score as seq_r
from transformers import AutoModelForTokenClassification, AutoTokenizer

from baselines import load_jsonl, predict_regex_entities, spans_to_token_bio
from train_rubert import LABELS, decode_char_spans, id2label

RUBERT_DIR = Path("artifacts/rubert/best_model")
OUT_EVAL_PATH = Path("artifacts/eval_summary.json")


def strict_entity_metrics(
    records: list[dict[str, Any]],
    preds_per_record: list[list[dict[str, Any]]],
    target_classes: set[str] | None = None,
) -> dict[str, Any]:
    """Строгое совпадение сущности: (start, end, label)."""
    classes = target_classes or {e["label"] for r in records for e in r["entities"]}
    tp = Counter()
    fp = Counter()
    fn = Counter()
    type_confusion = Counter()
    boundary_errors = Counter()

    for rec, pred_ents in zip(records, preds_per_record):
        gold_ents = [e for e in rec["entities"] if e["label"] in classes]
        p_ents = [e for e in pred_ents if e["label"] in classes]

        gold_set = {(e["start"], e["end"], e["label"]) for e in gold_ents}
        pred_set = {(e["start"], e["end"], e["label"]) for e in p_ents}

        for item in gold_set & pred_set:
            tp[item[2]] += 1
        for item in pred_set - gold_set:
            fp[item[2]] += 1
        for item in gold_set - pred_set:
            fn[item[2]] += 1

        # Диагностика путаницы типов и ошибок границ при пересечении спанов
        for g in gold_ents:
            for p in p_ents:
                overlap = min(g["end"], p["end"]) - max(g["start"], p["start"])
                if overlap > 0:
                    if g["label"] != p["label"]:
                        type_confusion[(g["label"], p["label"])] += 1
                    elif (g["start"], g["end"]) != (p["start"], p["end"]):
                        boundary_errors[g["label"]] += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1_list = []
    for cls in sorted(classes):
        c_tp, c_fp, c_fn = tp[cls], fp[cls], fn[cls]
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        rec = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": c_tp + c_fn,
        }
        if (c_tp + c_fn) > 0:
            f1_list.append(f1)

    tot_tp = sum(tp.values())
    tot_fp = sum(fp.values())
    tot_fn = sum(fn.values())
    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0

    return {
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "total_fn": tot_fn,
        "fn_by_class": {cls: int(fn[cls]) for cls in sorted(classes)},
        "per_class": per_class,
        "type_confusion": {f"{g}->{p}": cnt for (g, p), cnt in type_confusion.items()},
        "boundary_errors_by_class": dict(boundary_errors),
    }


def token_accuracy_aux(records: list[dict[str, Any]], preds_per_record: list[list[dict[str, Any]]]) -> float:
    correct = 0
    total = 0
    for rec, p_ents in zip(records, preds_per_record):
        gold_bio = spans_to_token_bio(rec["tokens"], rec["text"], rec["entities"])
        pred_bio = spans_to_token_bio(rec["tokens"], rec["text"], p_ents)
        for g_lbl, p_lbl in zip(gold_bio, pred_bio):
            total += 1
            if g_lbl == p_lbl:
                correct += 1
    return round(correct / total, 4) if total > 0 else 0.0


def bootstrap_micro_f1(
    records: list[dict[str, Any]],
    preds_per_record: list[list[dict[str, Any]]],
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    rng = random.Random(seed)
    n = len(records)
    scores: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        sample_recs = [records[i] for i in idxs]
        sample_preds = [preds_per_record[i] for i in idxs]
        m = strict_entity_metrics(sample_recs, sample_preds)
        scores.append(m["micro_f1"])
    arr = np.array(scores, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
    }


def predict_rubert_spans(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(RUBERT_DIR)
    model = AutoModelForTokenClassification.from_pretrained(RUBERT_DIR).to(device)
    model.eval()

    all_spans: list[list[dict[str, Any]]] = []
    for rec in records:
        enc = tokenizer(
            rec["text"],
            truncation=True,
            max_length=128,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        inputs = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()
        spans = decode_char_spans(rec["text"], pred_ids, offsets)
        all_spans.append(spans)
    return all_spans


def main() -> None:
    test_records = load_jsonl("data/test.jsonl")

    regex_preds = [predict_regex_entities(r["text"]) for r in test_records]
    rubert_preds = predict_rubert_spans(test_records)

    regex_strict = strict_entity_metrics(test_records, regex_preds, target_classes={"ПОЧТА", "ТЕЛЕФОН", "ИДЕНТИФИКАТОР"})
    rubert_strict = strict_entity_metrics(test_records, rubert_preds)
    rubert_boot = bootstrap_micro_f1(test_records, rubert_preds)
    rubert_tok_acc = token_accuracy_aux(test_records, rubert_preds)

    # Сводка для сравнения моделей
    summary = {
        "regex_covered_classes": regex_strict,
        "rubert_all_classes": rubert_strict,
        "rubert_token_accuracy_aux": rubert_tok_acc,
        "rubert_bootstrap_micro_f1_95ci": rubert_boot,
    }
    OUT_EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_EVAL_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== STRICT ENTITY METRICS: RUBERT (ALL CLASSES) ===")
    print(json.dumps(rubert_strict, ensure_ascii=False, indent=2))
    print(f"Auxiliary Token Accuracy: {rubert_tok_acc}")
    print(f"Bootstrap Micro-F1 95% CI: {rubert_boot}")


if __name__ == "__main__":
    main()