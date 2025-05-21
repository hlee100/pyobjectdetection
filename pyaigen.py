from roboflow import Roboflow

# YOLO Car Detection #1
def car_dec1():
    rf = Roboflow(api_key="2w6tioyytpofCPKvRF3n")
    project = rf.workspace("car-tracker").project("car-detection-i7ay0")
    version = project.version(1)
    dataset = version.download("yolov11")

    print(f"Dataset downloaded to: {dataset.location}")

# YOLO Car Detection #2
def car_dec2():
    rf = Roboflow(api_key="2w6tioyytpofCPKvRF3n")
    project = rf.workspace("car-tracker").project("car-detection-i7ay0")
    version = project.version(1)
    dataset = version.download("yolov11")

    print(f"Dataset downloaded to: {dataset.location}")

car_dec1()