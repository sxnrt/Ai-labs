from ultralytics import YOLO

def main():
    # Загружаем базовую предобученную модель YOLOv8 nano
    model = YOLO('yolov8n.pt')

    # Запускаем обучение (критерий E1 из лабораторной)
    model.train(
        data='configs/ppe.yaml',
        epochs=50,
        imgsz=640,
        batch=16,          # 8GB VRAM отлично справится с размером пакета 16
        seed=42,
        deterministic=True,
        project='output',
        name='e1-baseline'
    )

    # Оценка модели на тестовой выборке
    metrics = model.val(data='configs/ppe.yaml', split='test')
    print(f"mAP@0.5 на тесте: {metrics.box.map50:.4f}")

if __name__ == '__main__':
    main()