"""
Utility functions for PPE Detection project.
Includes helpers for drawing bounding boxes and loading model configs.
"""

import os
import cv2
import yaml


# Colors per class (BGR format, used by OpenCV)
CLASS_COLORS = {
    "head": (60, 76, 231),     # red — safety violation
    "helmet": (113, 204, 46),  # green — compliant
    "person": (219, 152, 52),  # blue
}


def load_class_names(data_yaml_path: str) -> list:
    """Load class names from a YOLO data.yaml file."""
    with open(data_yaml_path, "r") as f:
        config = yaml.safe_load(f)
    return config["names"]


def draw_detections(image, boxes, class_names, confs=None):
    """
    Draw bounding boxes on an image.

    Args:
        image: numpy array (BGR), the image to draw on.
        boxes: list of (class_id, x1, y1, x2, y2) tuples.
        class_names: list of class name strings, indexed by class_id.
        confs: optional list of confidence scores matching boxes.

    Returns:
        Annotated image (numpy array, BGR).
    """
    annotated = image.copy()

    for i, (cls_id, x1, y1, x2, y2) in enumerate(boxes):
        cls_name = class_names[cls_id]
        color = CLASS_COLORS.get(cls_name, (255, 255, 0))

        label = cls_name
        if confs is not None:
            label += f" {confs[i]:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated, label, (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )

    return annotated


def count_violations(boxes, class_names, violation_class="head"):
    """
    Count how many detections correspond to a safety violation
    (e.g. a 'head' detected without a helmet).

    Args:
        boxes: list of (class_id, x1, y1, x2, y2) tuples.
        class_names: list of class names.
        violation_class: class name considered a violation.

    Returns:
        int: number of violation detections.
    """
    violation_id = class_names.index(violation_class) if violation_class in class_names else -1
    return sum(1 for cls_id, *_ in boxes if cls_id == violation_id)