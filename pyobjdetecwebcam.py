from ultralytics import YOLO

model = YOLO("yolo12n.pt")

results = model.track(source=0, show=True, stream=True, tracker="bytetrack.yaml")

for r in results:
    boxes = r.boxes
    masks = r.masks
    probs = r.probs