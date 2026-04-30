from ultralytics import YOLO
import cv2

def main():
    model = YOLO("C:\\PyYolo\\runs\\detect\\train-2\\weights\\best.pt")

    results = model(source="moving-cars.mp4", show=True, stream=True)

    for r in results:
        boxes = r.boxes

if __name__ == '__main__':
     main()