"""So sánh hai chế độ trên ảnh độc lập có nhãn; không dùng ảnh train/test cũ.

python evaluate_field.py /duong/dan/field_test --model mobilenetv2
Folder ảnh có tên tương ứng class_names.json (10 lớp) hoặc unknown (ngoài phạm vi).
"""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageOps
import web_ai_benh_la_cay as web


def evaluate(root, model, output):
    allowed = {name: i for i, name in enumerate(web.EXPECTED)}
    allowed["unknown"] = -1
    rows = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name not in allowed:
            raise ValueError(f"Thư mục nhãn không hợp lệ: {folder.name}")
        expected = allowed[folder.name]
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            with Image.open(path) as im:
                img = ImageOps.exif_transpose(im).convert("RGB")
            old = web.predict(img, model, False, "original")
            new = web.predict(img, model, False, "field")
            rows.append({
                "file": str(path.relative_to(root)), "expected_id": expected,
                "original_id": old["candidate_id"], "original_score": old["score"],
                "field_candidate_id": new["candidate_id"], "field_score": new["score"],
                "field_accepted": new["accepted"], "field_agreement": new["agreement"],
                "field_margin": new["margin"], "reasons": " | ".join(new["reasons"]),
            })
    if not rows:
        raise ValueError("Không tìm thấy ảnh có nhãn trong thư mục đánh giá.")
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    known = [r for r in rows if r["expected_id"] >= 0]
    unknown = [r for r in rows if r["expected_id"] < 0]
    accepted = [r for r in known if r["field_accepted"]]
    def ratio(n, d):
        return round(n / d, 4) if d else None
    summary = {
        "known": len(known), "unknown": len(unknown),
        "original_top1_accuracy": ratio(sum(r["original_id"] == r["expected_id"] for r in known), len(known)),
        "field_top1_accuracy_before_rejection": ratio(sum(r["field_candidate_id"] == r["expected_id"] for r in known), len(known)),
        "field_coverage": ratio(len(accepted), len(known)),
        "field_accuracy_on_accepted": ratio(sum(r["field_candidate_id"] == r["expected_id"] for r in accepted), len(accepted)),
        "field_correct_and_accepted_rate": ratio(sum(r["field_candidate_id"] == r["expected_id"] for r in accepted), len(known)),
        "unknown_rejection_rate": ratio(sum(not r["field_accepted"] for r in unknown), len(unknown)),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Đã lưu:", output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", choices=list(web.MODELS), default="mobilenetv2")
    parser.add_argument("--output", type=Path, default=Path("field_results.csv"))
    args = parser.parse_args()
    evaluate(args.root, args.model, args.output)
