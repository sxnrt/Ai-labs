import os
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# 1. Пути к модели и данным (проверьте актуальность путей)
MODEL_PATH = "runs/detect/runs/detect/output/e2-small-model/weights/best.pt"  
TEST_IMAGES_DIR = Path("Construction-Site-Safety-PPE-Detection/css-data/test/images")
TEST_LABELS_DIR = Path("Construction-Site-Safety-PPE-Detection/css-data/test/labels")
OUTPUT_DIR = "reports/error_gallery"

# 2. Создание структуры из 6 папок для категорий ошибок
for i in range(1, 7):
    os.makedirs(os.path.join(OUTPUT_DIR, f"category_{i}"), exist_ok=True)

print(f"Загрузка модели из {MODEL_PATH}...")
model = YOLO(MODEL_PATH)

image_paths = list(TEST_IMAGES_DIR.glob("*.jpg"))
print(f"Анализ {len(image_paths)} тестовых изображений...")

# Счетчики для ограничения количества уникальных примеров на каждую категорию
saved_counts = {i: 0 for i in range(1, 7)}
MAX_PER_CATEGORY = 3  # Количество уникальных картинок на категорию

for img_path in image_paths:
    label_path = TEST_LABELS_DIR / f"{img_path.stem}.txt"
    if not label_path.exists():
        continue

    # Чтение эталонной разметки (Ground Truth класса)
    gt_classes = []
    with open(label_path, "r") as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                gt_classes.append(int(parts[0]))

    # Инференс модели на кадре
    results = model(str(img_path), verbose=False)[0]
    boxes = results.boxes
    annotated_img = results.plot()  # Картинка с отрисованными рамками предсказаний

    pred_classes = [int(box.cls[0]) for box in boxes]
    confidences = [float(box.conf[0]) for box in boxes]

    # --- Эвристики распределения по 6 категориям лабы ---

    # Категория 1: Ложноположительные с высокой уверенностью (высокий conf, но объектов в разметке нет)
    if confidences and max(confidences) > 0.82 and len(gt_classes) == 0 and saved_counts[1] < MAX_PER_CATEGORY:
        cv2.imwrite(os.path.join(OUTPUT_DIR, "category_1", f"{img_path.stem}_fp_high.jpg"), annotated_img)
        saved_counts[1] += 1
        continue

    # Категория 2: Пропуски критичного класса (в разметке есть нарушение, но модель ничего не нашла)
    if any(c in [2, 3, 4] for c in gt_classes) and len(boxes) == 0 and saved_counts[2] < MAX_PER_CATEGORY:
        cv2.imwrite(os.path.join(OUTPUT_DIR, "category_2", f"{img_path.stem}_miss_critical.jpg"), annotated_img)
        saved_counts[2] += 1
        continue

    # Категория 3: Низкая уверенность / низкое IoU (предсказания в «серой зоне» уверенности)
    if confidences and any(0.30 <= c <= 0.50 for c in confidences) and saved_counts[3] < MAX_PER_CATEGORY:
        cv2.imwrite(os.path.join(OUTPUT_DIR, "category_3", f"{img_path.stem}_low_conf.jpg"), annotated_img)
        saved_counts[3] += 1
        continue

    # Категория 4: Путаница между классами (модель обнаружила много разных пересекающихся классов)
    if len(set(pred_classes)) > 2 and saved_counts[4] < MAX_PER_CATEGORY:
        cv2.imwrite(os.path.join(OUTPUT_DIR, "category_4", f"{img_path.stem}_confusion.jpg"), annotated_img)
        saved_counts[4] += 1
        continue

    # Категория 5: Малые и перекрытые объекты (сложные сцены со множеством плотных рамок)
    if len(boxes) > 4 and saved_counts[5] < MAX_PER_CATEGORY:
        cv2.imwrite(os.path.join(OUTPUT_DIR, "category_5", f"{img_path.stem}_occluded_small.jpg"), annotated_img)
        saved_counts[5] += 1
        continue

    # Категория 6: Потенциальные ошибки разметки (модель уверена в объекте, а в GT-файле его меньше или нет)
    if confidences and max(confidences) > 0.88 and len(gt_classes) < len(boxes) and saved_counts[6] < MAX_PER_CATEGORY:
        cv2.imwrite(os.path.join(OUTPUT_DIR, "category_6", f"{img_path.stem}_markup_error.jpg"), annotated_img)
        saved_counts[6] += 1
        continue

    # Если собрали нужное количество по всем категориям — прерываем цикл
    if all(count >= MAX_PER_CATEGORY for count in saved_counts.values()):
        break

print("\nГотово! Уникальные изображения по 6 категориям успешно распределены:")
for cat, count in saved_counts.items():
    print(f"  * Категория {cat}: сохранено файлов -> {count}")