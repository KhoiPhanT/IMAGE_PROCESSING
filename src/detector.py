"""Single-image YOLOv5 inference with original-image coordinates."""

from pathlib import Path
import sys

import numpy as np
import torch

from src.preprocess import darken, equalize_luminance

ROOT = Path(__file__).resolve().parents[1]


def use_yolov5():
    vendor = ROOT / ".vendor" / "yolov5"
    if not (vendor / "models" / "common.py").exists():
        raise FileNotFoundError("Thiếu YOLOv5 v7.0. Xem README.md để cài.")
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))


class Detector:
    def __init__(self, weights, size=640, device="cpu"):
        use_yolov5()
        from models.common import DetectMultiBackend

        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device = torch.device(device)
        self.model = DetectMultiBackend(str(weights), device=self.device)
        self.size = size
        self.car_id = next((idx for idx, label in self.model.names.items() if label == "car"), None)
        if self.car_id is None:
            raise ValueError("Trọng số không có lớp car.")

    @torch.inference_mode()
    def predict(self, image, confidence=0.25, equalize=False, brightness=1.0):
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes

        prepared = darken(image, brightness) if brightness != 1.0 else image
        prepared = equalize_luminance(prepared) if equalize else prepared
        resized, ratio, padding = letterbox(prepared, self.size, auto=False, stride=self.model.stride)
        rgb = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1))
        tensor = torch.from_numpy(rgb).to(self.device).float().unsqueeze(0) / 255
        output = self.model(tensor)
        rows = non_max_suppression(output, confidence, 0.45, classes=[self.car_id], max_det=300)[0]
        boxes = scale_boxes(tensor.shape[-2:], rows[:, :4], image.shape, (ratio, padding))
        return [
            {"label": "car", "confidence": float(row[4]), "xyxy": [float(value) for value in box]}
            for box, row in zip(boxes.cpu().tolist(), rows.cpu().tolist())
        ]
