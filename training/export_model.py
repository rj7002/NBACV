"""Export best.pt to ONNX for fast CPU inference in production. Run once."""
from pathlib import Path
from ultralytics import YOLO

model_path = Path(__file__).parent / "yolo_runs" / "basketball_yolo11n" / "weights" / "best.pt"
model = YOLO(str(model_path))
model.export(format="onnx", imgsz=320, simplify=True, dynamic=True)
print("Exported → best.onnx")
