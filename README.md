# Phát hiện ô tô trong ảnh CCTV

Đồ án Xử lý ảnh số, đề 29. Ứng dụng nhận ảnh JPG/PNG và phát hiện một lớp `car`. Nhóm gồm Phan Thiện Khởi (24110260), Trần Nhật Tân (24110324) và Quách Tài Lợi (24110276).

## Cài đặt

Cần Python 3.12 và Git. Tạo môi trường bằng một trong các công cụ cài Python quen dùng. Ví dụ với uv:

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
mkdir -p .vendor weights data/raw
git clone --depth 1 --branch v7.0 https://github.com/ultralytics/yolov5.git .vendor/yolov5
curl -fL -o weights/yolov5n.pt https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.pt
curl -fL -o weights/yolov5s.pt https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt
```

## Tái tạo tập con

Tải đúng phiên bản 2 ở [UA-DETRAC trên Kaggle](https://www.kaggle.com/datasets/bratjay/ua-detrac-orig), đặt tệp tại `data/raw/ua-detrac-v2.zip`. Gói nén khoảng 9,9 GB. Mã đọc JPG và XML trong gói, lấy đúng lớp `car`, che vùng bỏ qua và gộp nhóm mã bốn chữ số đầu của video và các bí danh cảnh đã rà qua ảnh trước khi chia. Các mã nhóm là quy ước của đồ án. Mã này không phải metadata ID camera chính thức.

```sh
.venv/bin/python scripts/prepare_data.py data/raw/ua-detrac-v2.zip
.venv/bin/python scripts/audit_dataset.py data/car
```

Bản ghi xuất tại `data/car/manifest.csv` và `data/car/summary.json`. Ảnh kiểm nhãn nằm tại `runs/audit/`. Tên nguồn chính thức và bài báo gốc xem [UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac).

## Huấn luyện và đánh giá

Ví dụ trên Apple Silicon. Chọn `--device cpu` khi cần kiểm tra CPU, hoặc `--device 0` trên máy CUDA. Giữ cùng kích thước, batch và số epoch cho hai mô hình được so sánh.

```sh
.venv/bin/python scripts/train.py yolov5n --device mps --epochs 6 --batch 16 --size 416
.venv/bin/python scripts/train.py yolov5s --device mps --epochs 6 --batch 16 --size 416
.venv/bin/python -m scripts.evaluate runs/yolov5n/weights/best.pt --size 416 --output runs/eval/n-val.json
.venv/bin/python -m scripts.evaluate runs/yolov5s/weights/best.pt --size 416 --output runs/eval/s-val.json
```

Lệnh `.venv/bin/python scripts/run_study.py --size 416 --output runs/study-final` tự chạy so sánh, ghi cấu hình được chọn trước khi đo test và tạo `weights/demo.pt` cùng `weights/demo.json`. Dùng `--demo-dir runs/<mã-lần-chạy>/demo` khi cần giữ nguyên checkpoint demo của bản nộp. Truyền thêm `--nano`, `--small` và `--dataset` nếu huấn luyện bằng tên hoặc thư mục dữ liệu riêng.

Chọn checkpoint, ngưỡng và chế độ tiền xử lý bằng validation. Sau đó dùng `--split test --confidence <ngưỡng>` để đo kết quả cuối. Dùng `--equalize` cho biến thể cân bằng histogram kênh Y và `--brightness 0.6` cho bản giảm sáng. Khi train với kích thước khác 640, truyền cùng `--size` cho phần đánh giá. Các tệp JSON lưu kết quả tổng và từng ảnh để truy lại TP/FP/FN.

## Demo local

```sh
.venv/bin/streamlit run app.py --server.address 127.0.0.1
```

Thay đường dẫn bằng checkpoint đã chọn, dùng `CAR_SIZE`, `CAR_CONFIDENCE` và `CAR_EQUALIZE=1` nếu cấu hình đã khóa yêu cầu. Khi chuẩn bị demo có thể đặt checkpoint đã chọn là `weights/demo.pt`. Nếu mới cài và chưa huấn luyện, có thể thử riêng giao diện bằng `CAR_WEIGHTS=weights/yolov5n.pt`. Kết quả này thuộc checkpoint pretrained. Mở địa chỉ local mà Streamlit in ra rồi chọn ảnh JPG/PNG.

## Trách nhiệm

- Tân chịu trách nhiệm dữ liệu, tiền xử lý, hình minh họa và ví dụ lỗi.
- Khởi chịu trách nhiệm mô hình, phép đo và phần phương pháp/so sánh.
- Lợi chịu trách nhiệm giao diện, độ bền, tích hợp và ghép báo cáo.

Dữ liệu, trọng số, kết quả tạm và tài liệu ôn của nhóm lưu local. Đọc điều kiện sử dụng dữ liệu gốc trước khi phân phối ảnh.

## Kết quả của lần chạy nộp

Tập test nội bộ gồm 180 ảnh và 581 hộp nhãn car. Hai mô hình đều huấn luyện 6 epoch, batch 16, ảnh 416 × 416 trên Apple MPS. Chế độ demo chọn bằng validation là YOLOv5s, confidence 0,35 và tiền xử lý chuẩn.

| Cấu hình | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | IoU khớp |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv5n chuẩn | 0,613 | 0,309 | 0,829 | 0,568 | 0,768 |
| YOLOv5s chuẩn | 0,659 | 0,370 | 0,868 | 0,644 | 0,798 |
| YOLOv5s cân bằng Y | 0,646 | 0,356 | 0,882 | 0,616 | 0,791 |
| YOLOv5s giảm sáng 0,6 | 0,643 | 0,362 | 0,890 | 0,601 | 0,796 |

Kết quả chi tiết nằm tại `runs/study-final/test-summary.json`. IoU trong bảng là trung bình của các cặp hộp khớp ở ngưỡng 0,50. File Word trong `docs/` phân tích dữ liệu, mô hình và các ca dự đoán thực.
