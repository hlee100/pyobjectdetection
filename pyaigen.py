import os
from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()

# YOLO Car Detection #1
def carDetectionDataSet1():
    api_key = os.environ.get("ROBOFLOW_API_KEY")

    rf = Roboflow(api_key=api_key)
    project = rf.workspace("car-tracker").project("car-detection-i7ay0")
    version = project.version(1)
    dataset = version.download("yolo26")

    print(f"Dataset downloaded to: {dataset.location}")

carDetectionDataSet1()
                