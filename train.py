from pathlib import Path
import yaml
from ultralytics import YOLO

root = Path(r"C:\Users\user\dryleaves\Dry Leaves Model.v2i.yolo26")

# read the class names from Roboflow's file, then write a fixed copy
with open(root / "data.yaml") as f:
    old = yaml.safe_load(f)

new = {
    "path": str(root),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "names": old["names"],
}
with open(root / "fixed.yaml", "w") as f:
    yaml.dump(new, f)

model = YOLO("yolo26n.pt")  # if this gives an error, change to yolov8n.pt
model.train(
    data=str(root / "fixed.yaml"),
    epochs=20,
    imgsz=416,
    batch=8,
    device="cpu",
    workers=0,
)