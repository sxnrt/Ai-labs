from ultralytics import YOLO

# Загружаем базовую предобученную модель YOLOv8n
model = YOLO("yolov8n.pt")

# Запускаем предсказание на тестовой выборке без обучения
results = model.predict(
    source="Construction-Site-Safety-PPE-Detection/css-data/test/images",
    save=True,
    conf=0.25,
    max_det=10,  #инспекция первых изображений
)
print("Предсказания E0 сохранены в папке runs/predict!")