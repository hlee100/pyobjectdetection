from roboflow import Roboflow

# YOLO Car Detection
def car_dec():
    rf = Roboflow(api_key="2w6tioyytpofCPKvRF3n")
    project = rf.workspace("car-tracker").project("car-detection-i7ay0")
    version = project.version(1)
    dataset = version.download("yolov11")

    print(f"Dataset downloaded to: {dataset.location}")

# YOLO Facial Recongition
def face_rec():
    rf = Roboflow(api_key="2w6tioyytpofCPKvRF3n")
    project = rf.workspace("car-tracker").project("facial-recognition-olxbm")
    version = project.version(1)
    dataset = version.download("yolov11")

    print(f"Dataset downloaded to: {dataset.location}")