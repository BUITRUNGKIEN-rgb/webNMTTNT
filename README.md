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


## Chế độ ảnh thực tế (TTA)
- Mặc định phân tích 5 biến thể: gốc, lật ngang, xoay 90°, cắt nhẹ vùng trung tâm và tăng tương phản nhẹ. Các biến thể được xử lý tuần tự, không yêu cầu tải mô hình thứ hai.
- Lấy trung bình điểm Softmax; chỉ đưa ra nhãn khi điểm lớn nhất ≥ 0,70, chênh lệch top 1–2 ≥ 0,20, ít nhất 4/5 biến thể chọn cùng lớp và không có cảnh báo chất lượng ảnh nghiêm trọng.
- Khi không đủ điều kiện: kết quả "Chưa đủ tin cậy", kèm ứng viên, lý do và gợi ý chụp lại. Không xem đây là bộ phát hiện ảnh lạ đã kiểm định.
- Chế độ "Mô hình gốc" vẫn dùng một ảnh để đối chiếu, không từ chối theo ngưỡng. Grad-CAM giải thích lớp được chọn trên ảnh gốc, không giải thích trực tiếp điểm trung bình.
- Các ngưỡng trên là giả định ban đầu; trọng số và phạm vi 10 lớp không thay đổi. Chưa có số liệu chứng minh TTA cải thiện accuracy trên ảnh thực địa. Cần kiểm định, điều chỉnh ngưỡng trên validation độc lập trước khi báo cáo kết quả.

## Đánh giá trên ảnh thực địa độc lập
Tạo thư mục `field_test` chứa ảnh lá cà chua chưa dùng khi train/validation, chia thư mục theo đúng tên lớp trong `ket_qua_chia_tap/class_names.json`. Có thể thêm thư mục `unknown` chứa ảnh không phải lá cà chua hoặc bệnh chưa học để kiểm tra tỷ lệ từ chối. Không sử dụng tập test này để chỉnh tham số.

```bash
python evaluate_field.py field_test --model mobilenetv2 --output field_results.csv
```

Script in accuracy top-1 trước từ chối của mỗi chế độ, coverage (tỷ lệ ảnh hợp lệ được chấp nhận), accuracy trên phần được chấp nhận, tỷ lệ vừa đúng vừa được chấp nhận và tỷ lệ từ chối ảnh unknown; xuất CSV cho từng ảnh.

Để cải thiện khả năng tổng quát hóa thật sự, cần bổ sung dữ liệu có nhãn ngoài môi trường phòng thí nghiệm (ví dụ ảnh tự chụp, hoặc PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset; đối chiếu nhãn và quyền sử dụng trước khi dùng), tách train/validation/test theo nguồn và cây, fine-tune MobileNetV2 với learning rate thấp và augmentation phù hợp, so sánh trên cùng tập test thực địa giữ nguyên. Nếu cần hỗ trợ bệnh hoặc cây mới, phải mở rộng danh mục nhãn và huấn luyện đầu ra mới.

## Kiểm thử logic (không cần TensorFlow)
```bash
python -m pip install httpx
python -m unittest -v test_field_inference.py
```
Kiểm thử sử dụng model giả lập để xác minh luồng API, ảnh lỗi, chấp nhận/từ chối và chế độ đối chiếu; không đo accuracy mô hình thật.
