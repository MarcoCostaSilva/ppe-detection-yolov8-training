"""
Unit tests for the PPE Detection inference pipeline.

These tests validate the core logic (utils.py) without requiring
GPU access or downloading the full model — keeping them fast and
runnable in any CI environment (e.g. GitHub Actions).
"""

import sys
import os
import numpy as np

# Allow imports from src/ when running pytest from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from utils import draw_detections, count_violations, CLASS_COLORS


CLASS_NAMES = ["head", "helmet", "person"]


def test_class_colors_defined_for_all_classes():
    """Every class name should have an associated color for visualization."""
    for cls in CLASS_NAMES:
        assert cls in CLASS_COLORS, f"Missing color for class '{cls}'"


def test_draw_detections_returns_same_shape_image():
    """Drawing boxes should not change the image dimensions."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = [(0, 10, 10, 50, 50)]  # class_id=0 ('head')

    annotated = draw_detections(image, boxes, CLASS_NAMES)

    assert annotated.shape == image.shape


def test_draw_detections_with_no_boxes():
    """Drawing with an empty box list should return the image unchanged."""
    image = np.zeros((50, 50, 3), dtype=np.uint8)

    annotated = draw_detections(image, [], CLASS_NAMES)

    assert np.array_equal(annotated, image)


def test_count_violations_counts_only_head_class():
    """count_violations should only count 'head' (no-helmet) detections."""
    boxes = [
        (0, 0, 0, 10, 10),   # head -> violation
        (1, 0, 0, 10, 10),   # helmet -> compliant
        (0, 0, 0, 10, 10),   # head -> violation
        (2, 0, 0, 10, 10),   # person -> irrelevant
    ]

    violations = count_violations(boxes, CLASS_NAMES, violation_class="head")

    assert violations == 2


def test_count_violations_with_no_detections():
    """No boxes should mean zero violations."""
    violations = count_violations([], CLASS_NAMES, violation_class="head")
    assert violations == 0


def test_count_violations_with_invalid_class_name():
    """An unrecognized violation_class should result in zero matches, not an error."""
    boxes = [(0, 0, 0, 10, 10)]
    violations = count_violations(boxes, CLASS_NAMES, violation_class="nonexistent")
    assert violations == 0