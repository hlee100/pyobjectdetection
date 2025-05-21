from ultralytics import YOLO

path = "C:\\Py-Yolo\\Car-Detection-1\\data.yaml"

model = YOLO("yolo12n.pt")

model.train(data=path, epochs=100, imgsz=640)