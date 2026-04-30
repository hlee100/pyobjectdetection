from ultralytics import YOLO

def main():
    path = "C:\\PyYolo\\Car-Detection-1\\data.yaml"
    model = YOLO("yolo26n.pt")

    model.train(data=path, epochs=100, imgsz=640)

if __name__ == '__main__':
    main()