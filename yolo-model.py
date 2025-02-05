from ultralytics import YOLO

path = "C:\\py-yolo\\Facial-Recognition--1\\data.yaml"

model = YOLO("yolo11n.pt")

model.train(data=path, epochs=50, imgsz=640)