from roboflow import Roboflow

# YOLO Car Detection #1
def carDetectionDataSet1():
    rf = Roboflow(api_key="2w6tioyytpofCPKvRF3n")
    project = rf.workspace("car-tracker").project("car-detection-i7ay0")
    version = project.version(1)
    dataset = version.download("yolo26")

    print(f"Dataset downloaded to: {dataset.location}")

carDetectionDataSet1()
                