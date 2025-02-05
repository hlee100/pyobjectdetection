from ultralytics import YOLO

model = YOLO("runs\\detect\\train6\\weights\\best.pt")

results = model.track(source=0, show=True, tracker="bytetrack.yaml")