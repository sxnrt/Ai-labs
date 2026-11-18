from ultralytics import YOLO

# Загружаем модель более крупного масштаба (yolov8s)
model = YOLO("yolov8s.pt")

# Запускаем обучение второй конфигурации (эксперимент E2)
model.train(
    data="configs/ppe.yaml",
    epochs=50,
    imgsz=800,
    batch=16,
    seed=42,
    deterministic=True,
    project="runs/detect/output",
    name="e2-small-model",
)

# Проводим финальную валидацию на тестовой выборке
metrics = model.val(data="configs/ppe.yaml", split="test")
print(f"Итоговый mAP@0.5 для E2: {metrics.box.map50}")