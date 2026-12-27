"""Local Streamlit demo for car detection in still CCTV images."""

import json
import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.detector import Detector
from src.preprocess import equalize_luminance


@st.cache_resource
def load_detector(weights, size, modified):
    return Detector(weights, size=size)


def draw(image, detections):
    result = image.copy()
    for item in detections:
        x1, y1, x2, y2 = map(round, item["xyxy"])
        color = (50, 180, 30)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        label = f"car {item['confidence']:.2f}"
        cv2.putText(result, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return result


def main():
    st.set_page_config(page_title="Phát hiện ô tô", layout="wide")
    st.title("Phát hiện ô tô trong ảnh CCTV")
    uploaded = st.file_uploader("Chọn ảnh JPG hoặc PNG", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        return
    image = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Không đọc được ảnh. Hãy chọn một tệp JPG hoặc PNG hợp lệ.")
        return

    default = Path("weights/demo.pt")
    weights = Path(os.environ.get("CAR_WEIGHTS", str(default)))
    if not weights.is_file():
        st.error("Chưa có trọng số demo. Xem hướng dẫn trong README.md.")
        return
    config_path = weights.with_suffix(".json")
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    default_confidence = float(os.environ.get("CAR_CONFIDENCE", config.get("confidence", 0.25)))
    default_equalize = os.environ.get("CAR_EQUALIZE", str(int(config.get("equalize", False)))) == "1"
    size = int(os.environ.get("CAR_SIZE", config.get("size", 640)))
    confidence = st.slider("Ngưỡng độ tin cậy", 0.05, 0.95, default_confidence, 0.05)
    equalize = st.checkbox("Cân bằng histogram trên kênh sáng", value=default_equalize)
    model = load_detector(str(weights), size, weights.stat().st_mtime_ns)
    result = model.predict(image, confidence, equalize)
    a, b, c = st.columns(3)
    a.image(image, channels="BGR", caption="Ảnh gốc", width="stretch")
    intermediate = equalize_luminance(image) if equalize else image
    b.image(intermediate, channels="BGR", caption="Ảnh trước letterbox", width="stretch")
    c.image(draw(image, result), channels="BGR", caption="Kết quả", width="stretch")
    if result:
        st.metric("Số ô tô phát hiện", len(result))
    else:
        st.info("Không phát hiện ô tô tại ngưỡng đã chọn.")


if __name__ == "__main__":
    main()
