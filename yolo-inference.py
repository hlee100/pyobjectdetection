from ultralytics import YOLO

model = YOLO("runs\\detect\\train4\\weights\\best.pt")

results = model(source="moving-cars.mp4", show=True, stream=True)

for r in results:
    boxes = r.boxes
    masks = r.masks
    probs = r.probs