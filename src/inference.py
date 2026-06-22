"""
Standalone inference script for the PPE Detection model.

Downloads the trained model from Hugging Face Hub and runs detection
on a given image, printing results and optionally saving an annotated output.

Usage:
    python src/inference.py --image path/to/image.jpg --output path/to/output.jpg
"""

import argparse
import os
import cv2
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

from utils import draw_detections, count_violations

# Class names match the order used during training (data.yaml)
CLASS_NAMES = ["head", "helmet", "person"]

HF_REPO_ID = "marco1988/ppe-detection-yolov8"
HF_FILENAME = "best.pt"


def load_model(local_dir: str = "./model") -> YOLO:
    """Download (if needed) and load the trained YOLOv8 model."""
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        local_dir=local_dir,
    )
    return YOLO(model_path)


def run_inference(model: YOLO, image_path: str, conf: float = 0.4):
    """
    Run inference on a single image.

    Args:
        model: loaded YOLO model.
        image_path: path to the input image.
        conf: confidence threshold for detections.

    Returns:
        tuple: (original image, list of (class_id, x1, y1, x2, y2), list of confidences)
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    results = model.predict(source=image_path, conf=conf, verbose=False)
    result = results[0]

    image = cv2.imread(image_path)
    boxes = []
    confs = []

    for box in result.boxes:
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        boxes.append((cls_id, x1, y1, x2, y2))
        confs.append(float(box.conf[0]))

    return image, boxes, confs


def main():
    parser = argparse.ArgumentParser(description="Run PPE detection on an image.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--output", default=None, help="Path to save annotated image.")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold.")
    args = parser.parse_args()

    model = load_model()
    image, boxes, confs = run_inference(model, args.image, conf=args.conf)

    print(f"Detections found: {len(boxes)}")
    for (cls_id, x1, y1, x2, y2), c in zip(boxes, confs):
        print(f"  {CLASS_NAMES[cls_id]} ({c:.2f}) at [{x1}, {y1}, {x2}, {y2}]")

    violations = count_violations(boxes, CLASS_NAMES, violation_class="head")
    print(f"\nSafety violations (no helmet detected): {violations}")

    if args.output:
        annotated = draw_detections(image, boxes, CLASS_NAMES, confs)
        cv2.imwrite(args.output, annotated)
        print(f"Annotated image saved to: {args.output}")


if __name__ == "__main__":
    main()