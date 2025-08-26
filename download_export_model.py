import os
import argparse
from pathlib import Path

# This script checks if the ONNX model exists, and if not, downloads YOLO weights and exports to ONNX
# For YOLOv8, requires ultralytics package

def download_and_export_yolo(model_path, yolo_version=8, model_input_height=640, model_input_width=640):
    try:
        import ultralytics
    except ImportError:
        print("ultralytics not installed. Installing...")
        os.system("pip install ultralytics")
        import ultralytics
    pt_model = Path(f"yolov{yolo_version}n-seg.pt")
    if not pt_model.exists():
        print(f"Downloading YOLOv{yolo_version}n-seg.pt...")
        ultralytics.YOLO(f"yolov{yolo_version}n-seg").download()
    print("Exporting to ONNX...")
    model = ultralytics.YOLO(str(pt_model))
    exported_filename = model.export(format="onnx", opset=15, imgsz=(model_input_height, model_input_width))
    assert exported_filename, f"Failed to export yolov{yolo_version}n.pt to onnx"
    os.rename(exported_filename, model_path)
    print(f"Model exported to {model_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download YOLO weights and export to ONNX if model is missing.")
    parser.add_argument('--model', type=str, required=True, help="Path to ONNX model file.")
    parser.add_argument('--yolo-version', type=int, default=8, help="YOLO version (default: 8)")
    parser.add_argument('--input-width', type=int, default=640, help="Model input width")
    parser.add_argument('--input-height', type=int, default=640, help="Model input height")
    args = parser.parse_args()
    if not os.path.exists(args.model):
        download_and_export_yolo(args.model, args.yolo_version, args.input_height, args.input_width)
    else:
        print(f"Model {args.model} already exists.")
