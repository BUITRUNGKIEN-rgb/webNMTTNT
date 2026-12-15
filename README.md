# LeafVision AI — UNETI

Website phân loại 10 tình trạng lá cà chua với Custom CNN và MobileNetV2. Kết quả Test PlantVillage trong báo cáo: 79,78% và 91,76%. Không phải kết quả kiểm chứng ngoài thực địa.

## Mô hình
Đặt `cnn.keras` và `mobilenetv2.keras` tại thư mục gốc repository (hoặc thư mục `ket_qua_cnn` và `ket_qua_mobilenet` tương ứng). Sử dụng checkpoint do nhóm huấn luyện; không cần train lại.

## Chạy local
`python -m pip install -r requirements.txt`

`python web_ai_benh_la_cay.py`

Mở http://127.0.0.1:8000.

## Render
Web Service, Python, nhánh main. Build: `pip install -r requirements.txt`. Start: `uvicorn web_ai_benh_la_cay:app --host 0.0.0.0 --port $PORT`. Health check: `/healthz`. Kiểm tra checkpoint và thực hiện dự đoán trước khi công bố đường dẫn. Gói miễn phí có thể thiếu RAM cho TensorFlow.

Không cần API key. Không đưa dữ liệu gốc hay thông tin đăng nhập lên GitHub.
