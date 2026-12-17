"""Suy luận nhiều biến thể ảnh (TTA) và cảnh báo không chắc chắn.

Không thay đổi trọng số mô hình. Các ngưỡng là giá trị khởi đầu, chưa được
hiệu chỉnh trên ảnh thực địa. Không phải bộ phát hiện ảnh ngoài phân phối.
"""
import numpy as np
from PIL import Image, ImageEnhance, ImageOps

MIN_SCORE = 0.70
MIN_MARGIN = 0.20
MIN_AGREEMENT = 0.80


def image_quality(image):
    image = image.convert("RGB")
    sample = image.copy()
    sample.thumbnail((256, 256))
    rgb = np.asarray(sample, dtype=np.float32)
    grey = np.asarray(sample.convert("L"), dtype=np.float32)
    issues = []
    if min(image.size) < 96:
        issues.append("Ảnh quá nhỏ; hãy dùng ảnh có cạnh ngắn ít nhất 96 px.")
    if grey.std() < 8:
        issues.append("Ảnh gần như đồng màu hoặc thiếu chi tiết.")
    if np.mean((grey < 8) | (grey > 247)) > 0.95:
        issues.append("Ảnh quá tối hoặc quá sáng.")
    hints = []
    if np.mean(np.ptp(rgb, axis=2)) < 5:
        hints.append("Ảnh gần như đen trắng; màu sắc triệu chứng có thể bị mất.")
    return issues, hints


def field_views(image):
    """Yield từng ảnh để không phải giữ nhiều batch TensorFlow cùng lúc."""
    yield "Ảnh gốc", image
    small = image.copy()
    small.thumbnail((896, 896), Image.Resampling.LANCZOS)
    yield "Lật ngang", ImageOps.mirror(small)
    yield "Xoay 90 độ", small.transpose(Image.Transpose.ROTATE_90)
    w, h = small.size
    dx, dy = int(w * .06), int(h * .06)
    yield "Cắt nhẹ vùng trung tâm", small.crop((dx, dy, w - dx, h - dy))
    yield "Tăng tương phản nhẹ", ImageEnhance.Contrast(small).enhance(1.15)


def validate_probabilities(p, classes=10):
    p = np.asarray(p, dtype=float)
    if p.shape != (classes,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1, atol=1e-3):
        raise ValueError("Đầu ra Softmax không hợp lệ.")
    return p


def summarize_views(probabilities, quality_issues=()):
    scores = np.stack([validate_probabilities(p) for p in probabilities])
    average = scores.mean(axis=0)
    ranked = np.argsort(-average)
    first, second = map(int, ranked[:2])
    margin = float(average[first] - average[second])
    votes = int((scores.argmax(axis=1) == first).sum())
    agreement = votes / len(scores)
    reasons = list(quality_issues)
    if average[first] < MIN_SCORE:
        reasons.append("Điểm tổng hợp thấp hơn 70%.")
    if margin < MIN_MARGIN:
        reasons.append("Hai lớp đứng đầu chênh lệch dưới 20 điểm phần trăm.")
    if agreement < MIN_AGREEMENT:
        reasons.append("Các biến thể ảnh chưa thống nhất (dưới 80%).")
    return average, {
        "candidate_id": first, "accepted": not reasons, "margin": margin,
        "agreement": agreement, "votes": votes, "views": len(scores),
        "reasons": reasons,
    }
