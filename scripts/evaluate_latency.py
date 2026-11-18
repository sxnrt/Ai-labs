import time
from pathlib import Path
import numpy as np
from ultralytics import YOLO
import torch

# Загружаем лучшую модель (эксперимент E2)
MODEL_PATH = "runs/detect/runs/detect/output/e2-small-model/weights/best.pt" # Укажите актуальный путь к весам E2
model = YOLO(MODEL_PATH)

# Путь к тестовым изображениям
test_images_dir = Path("Construction-Site-Safety-PPE-Detection/css-data/test/images")
image_paths = list(test_images_dir.glob("*.jpg"))[:100] # Берем до 100 тестовых кадров

latencies = []

print(f"Запуск замеров latency на {len(image_paths)} изображениях (GPU: RTX 2060 Super)...")

# Прогрев модели (warmup)
if len(image_paths) > 0:
    _ = model(image_paths[0], verbose=False)

for img_path in image_paths:
    start_time = time.perf_counter()
    
    # Полный цикл обработки: препроцессинг -> инференс -> постпроцессинг (NMS)
    results = model(str(img_path), verbose=False)
    
    end_time = time.perf_counter()
    elapsed_ms = (end_time - start_time) * 1000.0
    latencies.append(elapsed_ms)

if latencies:
    latencies = np.array(latencies)
    median_latency = np.median(latencies)
    p95_latency = np.percentile(latencies, 95)
    fps = 1000.0 / np.mean(latencies)

    print("\n" + "="*40)
    print("РЕЗУЛЬТАТЫ СИСТЕМНОЙ ОЦЕНКИ (LATENCY):")
    print(f"  * Медиана задержки: {median_latency:.2f} мс")
    print(f"  * 95-й процентиль (P95): {p95_latency:.2f} мс")
    print(f"  * Средняя пропускная способность: {fps:.2f} FPS")
    print("="*40)
else:
    print("Тестовые изображения не найдены. Проверьте путь к директории.")