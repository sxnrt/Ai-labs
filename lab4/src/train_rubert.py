import json
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

MODEL_NAME = "DeepPavlov/rubert-base-cased"
SUBWORD_STRATEGY = "I"  # Варианты: "I" (согласованная I-метка) или "-100" (игнорировать хвост слова)
SEED = 42
MAX_LENGTH = 128
LEARNING_RATE = 3e-5
BATCH_SIZE = 16
NUM_EPOCHS = 6
WEIGHT_DECAY = 0.01
OUT_DIR = Path("artifacts/rubert")

LABELS = [
    "O",
    "B-ИМЯ", "I-ИМЯ",
    "B-ДАТА", "I-ДАТА",
    "B-ТЕЛЕФОН", "I-ТЕЛЕФОН",
    "B-ПОЧТА", "I-ПОЧТА",
    "B-ИДЕНТИФИКАТОР", "I-ИДЕНТИФИКАТОР",
    "B-МЕСТО", "I-МЕСТО",
    "B-ОРГАНИЗАЦИЯ", "I-ОРГАНИЗАЦИЯ",
    "B-ВОЗРАСТ", "I-ВОЗРАСТ",
]
label2id = {lbl: idx for idx, lbl in enumerate(LABELS)}
id2label = {idx: lbl for idx, lbl in enumerate(LABELS)}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def align_bio_with_subwords(
    text: str,
    entities: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int = MAX_LENGTH,
    strategy: str = SUBWORD_STRATEGY,
) -> dict[str, Any]:
    """Согласует символьные сущности / BIO-метки с подтокенами Fast-токенизатора."""
    encoding = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    offsets = encoding["offset_mapping"]
    word_ids = encoding.word_ids()
    aligned_labels: list[int] = []
    prev_word_id: int | None = None

    for (start_ch, end_ch), word_id in zip(offsets, word_ids):
        # Спецтокены ([CLS], [SEP], [PAD]) или пустой спан -> -100
        if word_id is None or (start_ch == 0 and end_ch == 0):
            aligned_labels.append(-100)
            prev_word_id = word_id
            continue

        # Определяем метку подтокена по символьному диапазону сущности
        tok_label = "O"
        for ent in entities:
            if start_ch >= ent["start"] and end_ch <= ent["end"]:
                is_first_char_of_ent = start_ch == ent["start"]
                if strategy == "I":
                    tok_label = f"B-{ent['label']}" if is_first_char_of_ent else f"I-{ent['label']}"
                elif strategy == "-100":
                    if word_id != prev_word_id and is_first_char_of_ent:
                        tok_label = f"B-{ent['label']}"
                    elif word_id != prev_word_id:
                        tok_label = f"I-{ent['label']}"
                    else:
                        aligned_labels.append(-100)
                        prev_word_id = word_id
                        tok_label = None
                break

        if tok_label is not None:
            # Если внутри одного слова начался новый подтокен при выбранной стратегии "I"
            if strategy == "I" and word_id == prev_word_id and tok_label.startswith("B-"):
                tok_label = "I-" + tok_label[2:]
            aligned_labels.append(label2id[tok_label])

        prev_word_id = word_id

    encoding["labels"] = aligned_labels
    return encoding


def decode_char_spans(text: str, pred_label_ids: list[int], offsets: list[tuple[int, int]]) -> list[dict[str, Any]]:
    """Восстанавливает сущности в символьных позициях исходного текста из предсказаний BIO."""
    spans: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for lid, (start_ch, end_ch) in zip(pred_label_ids, offsets):
        if start_ch == 0 and end_ch == 0 or lid < 0:
            if current is not None:
                spans.append(current)
                current = None
            continue

        lbl = id2label[int(lid)]
        if lbl == "O":
            if current is not None:
                spans.append(current)
                current = None
            continue

        prefix, ent_type = lbl.split("-", 1)
        if prefix == "B":
            if current is not None:
                spans.append(current)
            current = {"start": start_ch, "end": end_ch, "label": ent_type}
        elif prefix == "I":
            if current is not None and current["label"] == ent_type:
                current["end"] = end_ch
            elif current is None:
                # Допускаем стартовый I- как начало сущности при неидеальных предсказаниях
                current = {"start": start_ch, "end": end_ch, "label": ent_type}
            else:
                spans.append(current)
                current = {"start": start_ch, "end": end_ch, "label": ent_type}

    if current is not None:
        spans.append(current)

    # Обогащаем текстом сущности для удобной проверки
    for sp in spans:
        sp["text"] = text[sp["start"] : sp["end"]]
    return spans


def make_compute_metrics(id_to_lbl: dict[int, str]):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        true_seqs: list[list[str]] = []
        pred_seqs: list[list[str]] = []

        for pred_row, label_row in zip(preds, labels):
            t_seq: list[str] = []
            p_seq: list[str] = []
            for p_id, l_id in zip(pred_row, label_row):
                if l_id != -100:
                    t_seq.append(id_to_lbl[int(l_id)])
                    p_seq.append(id_to_lbl[int(p_id)])
            true_seqs.append(t_seq)
            pred_seqs.append(p_seq)

        return {
            "precision": precision_score(true_seqs, pred_seqs),
            "recall": recall_score(true_seqs, pred_seqs),
            "f1": f1_score(true_seqs, pred_seqs),
        }

    return compute_metrics


def main() -> None:
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_raw = load_jsonl("data/train.jsonl")
    val_raw = load_jsonl("data/val.jsonl")
    test_raw = load_jsonl("data/test.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = Dataset.from_list([
        align_bio_with_subwords(r["text"], r["entities"], tokenizer, MAX_LENGTH, SUBWORD_STRATEGY)
        for r in train_raw
    ])
    val_ds = Dataset.from_list([
        align_bio_with_subwords(r["text"], r["entities"], tokenizer, MAX_LENGTH, SUBWORD_STRATEGY)
        for r in val_raw
    ])
    test_ds = Dataset.from_list([
        align_bio_with_subwords(r["text"], r["entities"], tokenizer, MAX_LENGTH, SUBWORD_STRATEGY)
        for r in test_raw
    ])

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    )

    training_args = TrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        seed=SEED,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=10,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=make_compute_metrics(id2label),
    )

    trainer.train()

    best_model_dir = OUT_DIR / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    val_metrics = trainer.evaluate(val_ds, metric_key_prefix="val")
    test_pred_out = trainer.predict(test_ds)
    test_logits = test_pred_out.predictions
    test_labels = test_pred_out.label_ids
    test_preds = np.argmax(test_logits, axis=-1)

    true_seqs: list[list[str]] = []
    pred_seqs: list[list[str]] = []
    decoded_samples: list[dict[str, Any]] = []

    for rec, p_row, l_row, off_row in zip(test_raw, test_preds, test_labels, test_ds["offset_mapping"]):
        t_seq = [id2label[int(l)] for p, l in zip(p_row, l_row) if l != -100]
        p_seq = [id2label[int(p)] for p, l in zip(p_row, l_row) if l != -100]
        true_seqs.append(t_seq)
        pred_seqs.append(p_seq)

        spans = decode_char_spans(rec["text"], p_row.tolist(), off_row)
        decoded_samples.append({
            "id": rec["id"],
            "text": rec["text"],
            "gold_entities": rec["entities"],
            "pred_spans": spans,
        })

    report_str = classification_report(true_seqs, pred_seqs, digits=4)
    summary = {
        "model_name": MODEL_NAME,
        "subword_strategy": SUBWORD_STRATEGY,
        "seed": SEED,
        "hyperparams": {
            "max_length": MAX_LENGTH,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "num_train_epochs": NUM_EPOCHS,
            "weight_decay": WEIGHT_DECAY,
            "best_checkpoint_metric": "val_f1",
        },
        "val_metrics": val_metrics,
        "test_metrics": {
            "precision": precision_score(true_seqs, pred_seqs),
            "recall": recall_score(true_seqs, pred_seqs),
            "f1": f1_score(true_seqs, pred_seqs),
        },
        "classification_report": report_str,
        "sample_predictions": decoded_samples[:5],
    }

    (OUT_DIR / "rubert_eval.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== VAL METRICS ===")
    print(json.dumps(val_metrics, ensure_ascii=False, indent=2))
    print("=== TEST REPORT ===")
    print(report_str)
    print("=== SAMPLE DECODED SPANS ===")
    print(json.dumps(decoded_samples[:3], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()