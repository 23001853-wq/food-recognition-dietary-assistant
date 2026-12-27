"""Publish measured local progress and a readable deadline demonstration report."""

import csv
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from food_assistant.data_pipeline.atomic import atomic_write_json
from food_assistant.v41.inventory import digest

ROOT = Path(".")
REPORT = ROOT / "reports/v4.1/fast"
WORK = ROOT / "artifacts/reports/v41/deadline"
MODELS = ("efficientnet_b0", "mobilenet_v3_large", "resnet50")
SOURCE = (
    "src/food_assistant/v41/auto_manifest.py",
    "src/food_assistant/v41/index.py",
    "src/food_assistant/v41/training.py",
    "src/food_assistant/v41/visual.py",
    "src/food_assistant/v41/segmentation.py",
    "src/food_assistant/v41/demo.py",
    "src/food_assistant/v41/jobs.py",
    "tests/unit/test_v41_automatic.py",
    "scripts/run_demo_v41.py",
    "scripts/compare_v41.py",
    "scripts/visual_demo_v41.py",
    "scripts/complete_grounded_v41.py",
    "scripts/package_jobs_v41.py",
    "scripts/automatic_v41.py",
    "scripts/report_fast_v41.py",
    "scripts/demo_v41.py",
    "Demo-V41.cmd",
    "Resume-V41.cmd",
)


def read(path):
    """Read measured JSON evidence from a published local artifact."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    """Render actual metrics, retain limitations and update progress without rehashing raw data."""
    comparison = read(WORK / "comparison.json")
    visual = read(WORK / "visual_audit.json")
    audit = read(WORK / "audit.json")
    mask_paths = sorted(Path("artifacts/reports/v41/grounded").rglob("evidence.json"))
    masks = [read(path) for path in mask_paths]
    with (WORK / "development.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    summary = dict(
        status="PARTIAL",
        evidence_type="real official Train development sample",
        sample=audit["sample"],
        train=sum(row["split"] == "train" for row in samples),
        validation=sum(row["split"] == "val" for row in samples),
        classes=len({row["class_id"] for row in samples}),
        official_test_evaluated=False,
        production_eligible=False,
        results=comparison["results"],
        visual=dict(
            images=visual["count"],
            seconds=visual["seconds"],
            removed=visual["removed"],
            largest_cross_partition_sscd=visual["neighbors"][0]["score"],
        ),
        pseudo_masks=masks,
    )
    atomic_write_json(REPORT / "metrics.json", summary)
    entries = []
    for name in MODELS:
        metrics = comparison["results"][name]
        cfg = read(WORK / name / "config.json")
        history = read(WORK / name / "history.json")
        matrix = metrics["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(9, 8))
        chart = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(cfg["labels"])), cfg["labels"], rotation=55, ha="right")
        ax.set_yticks(range(len(cfg["labels"])), cfg["labels"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True class")
        fig.colorbar(chart, ax=ax)
        fig.tight_layout()
        fig.savefig(WORK / name / "confusion_matrix.png", dpi=120)
        plt.close(fig)
        entries.append(
            f"|{name}|{metrics['top1_accuracy']:.2%}|{metrics['macro_f1']:.4f}|"
            f"{sum(row['seconds'] for row in history):.1f}|"
        )
    table = "\n".join(
        ["|CNN|Validation accuracy|Macro F1|Measured epoch seconds|", "|---|---|---|---|", *entries]
    )
    method = "SSCD và CLIP" if "clip_flags" in visual else "SSCD"
    text = f"""# Tiến độ chạy tự động V4.1

Trạng thái tổng thể PARTIAL. Nhánh Linh, phát triển nối tiếp verification_02.
Các số liệu dưới đây được chạy trên ảnh Food-101 thật thuộc Official Train.
Không đánh giá Official Test hoặc thay đổi raw và split cũ.

## Kết quả và phạm vi

- Manifest máy đánh giá ở manifest-auto-v2. Giữ nguyên 25.250 Test, Train 68.137,
  Validation 7.575. Loại khỏi manifest dẫn xuất 38 ảnh, raw vẫn giữ nguyên.
- 32 ảnh cùng nhãn dư thừa, 4 ảnh xung đột nhãn được cách ly,
  2 ảnh phía Train có checksum trùng Test được cách ly.
- manifest-auto-provisional là bản cũ không hợp lệ do chưa cách ly hai ảnh trùng Test.
  Không được dùng để huấn luyện. Dùng manifest-auto-v2.
- Chọn 400 Train và 100 Validation, 10 lớp đã có mapping dinh dưỡng, seed 42.
  Cố định backbone pretrained, huấn luyện head bốn epoch CPU, kích thước 160.
- Resume EfficientNet-B0 từ epoch 1 sang epoch 4 thực sự đã chạy.
  Best và last cùng export kiểm tra load lại được lưu cho cả ba CNN.
- Ngân sách này phục vụ demo và kiểm tra toàn luồng. Chưa so sánh chính thức 101 lớp.

{table}

- {method} đã chạy trên 500 ảnh mẫu trong {visual["seconds"]:.3f} giây.
  Không đổi nhãn hay loại ảnh.
  Điểm SSCD lớn nhất giữa Train và Validation là {visual["neighbors"][0]["score"]:.4f}.
  Điểm tương đồng chưa được hiệu chuẩn, không suy ra precision/recall.
- Grounding DINO tiny và SAM base đã tạo {len(masks)} pseudo-mask thực trên các ID development
  khóa từ trước, prompt tổng quát. Không có Ground Truth, chưa nghiệm thu chất lượng.
  Ảnh salad giữ cả món ở phía sau, còn lỗi chọn vùng mục tiêu.
- DeepLabV3 forward/backward, Ignore và checkpoint/resume đã kiểm thử tổng hợp.
  Chưa có huấn luyện DeepLabV3 trên Ground Truth thật.
- Annotation GUI đã chạy Save, Reload, Undo và quản lý năm lớp.
- Giao diện Streamlit dùng checkpoint thật, tra dữ liệu dinh dưỡng có sẵn.
  HTTP health 200 tại http://127.0.0.1:8514.

## Kaggle và kiểm thử

Mười notebook gọi chung jobs.py. Đã biên dịch các code cell và kiểm tra dispatcher.
Package nguồn đã đóng gói, kiểm tra lại checksum từng member.
Chưa chạy GPU Kaggle, chưa xác nhận output bền vững hay quota.
Không upload dữ liệu hoặc weights trong đợt này.
Quyền phân phối lại vẫn theo báo cáo license cũ, chưa đủ điều kiện upload công khai.

Bốn test mới PASS trong automatic_tests.log, gồm FAISS save/reload và chống sửa ID,
chặn ID Test trong training CSV, compile 10 notebook và lưu báo cáo khi preflight lỗi.
Test demo dùng checkpoint thật PASS theo demo.md, test DeepLabV3 tổng hợp PASS theo
segmentation.md. Không gọi kiểm thử tổng hợp là thực nghiệm chất lượng segmentation.

## Lỗi đã xử lý và quyết định tự chủ

Tải weights ban đầu bị timeout. Tiếp tục tải ResNet50 bằng curl resume, xác minh hash
từ torchvision. Grounding DINO/SAM thiếu các đoạn 6 MiB. Ghép từ cache và tải phần thiếu,
xác minh toàn file bằng SHA-256 LFS chính thức trước khi chạy.
Đã sửa import ordering Ruff của test mới. Không tắt kiểm thử.

Theo yêu cầu tự động, dùng quyết định AI_REVIEWED_PROVISIONAL cho dữ liệu dẫn xuất,
cách ly xung đột thay vì tự đổi nhãn. Không gán HUMAN_VERIFIED cho nhãn tự động.
Giữ demo RGB đang hoạt động trong khi chưa đủ bằng chứng nghiệm thu segmentation.
Không thay pointer production hay ghi đè checkpoint lịch sử.

## Tái chạy

~~~powershell
$env:PYTHONPATH='src;artifacts/reports/v41_deps;artifacts/reports/grounded_deps'
.venv-311/Scripts/python.exe scripts/automatic_v41.py
.venv-311/Scripts/python.exe -m pytest tests/unit/test_v41_automatic.py -q
.venv-311/Scripts/python.exe scripts/package_jobs_v41.py
~~~

Mở Demo-V41.cmd để chạy giao diện. Resume-V41.cmd tiếp tục các stage local còn thiếu,
tái sử dụng artifact đã tồn tại. Log từng stage ở reports/v4.1/fast.
Source đã thay đổi được ghi trong changed_files.md.

## Công việc còn thiếu

Duyệt cặp ứng viên SSCD trên Official Train, kiểm chứng độc lập để khóa ngưỡng,
Manifest V4 chính thức, GT segmentation độc lập, huấn luyện GPU 101 lớp,
OOD calibration, Final Test và release production còn INCOMPLETE.
Hai tài liệu môn học chưa truy cập vẫn INCOMPLETE.
Không có người kiểm duyệt vẫn có thể tiếp tục demo và mã nguồn.
Bằng chứng kiểm chứng độc lập cần có để kết luận nghiên cứu chính thức.

Các artifact lớn nằm trong artifacts/reports/v41, trọng số nguồn ở LOCALAPPDATA.
Không commit, push hoặc sửa dữ liệu raw và manifest V1/V2/V3.
"""
    (REPORT / "report.md").write_text(text, encoding="utf8")
    (REPORT / "changed_files.md").write_text(
        "# File phát triển V4.1\n\n"
        + "\n".join(f"- {p}" for p in SOURCE)
        + "\n- notebooks/kaggle/v4/*.ipynb\n- configs/v41/jobs.json\n",
        encoding="utf8",
    )
    tests = dict(
        automatic=dict(status="PASS", count=4, evidence="automatic_tests.log"),
        kaggle_gpu=dict(status="NOT_RUN"),
        deep_lab_quality=dict(status="NOT_RUN"),
        cnn_real_sample=dict(status="PASS", models=list(MODELS), epochs=4),
        masks=dict(status="PASS", scope="inference smoke", count=len(masks)),
    )
    atomic_write_json(REPORT / "test_results.json", tests)
    charts = "".join(
        f"<article><h2>{name}</h2><p>Accuracy {comparison['results'][name]['top1_accuracy']:.0%}"
        f" · Macro F1 {comparison['results'][name]['macro_f1']:.4f}</p>"
        f'<img src="{WORK.as_posix()}/{name}/learning_curve.png" alt="Learning curve">'
        f'<img src="{WORK.as_posix()}/{name}/confusion_matrix.png" '
        'alt="Confusion matrix"></article>'
        for name in MODELS
    )
    previews = "".join(
        f"<article><h2>{html.escape(read(p)['image_id'])}</h2>"
        f'<img src="{p.parent.as_posix()}/overlay.png" alt="Pseudo-mask overlay">'
        f'<img src="{p.parent.as_posix()}/crop.png" alt="Food crop"></article>'
        for p in mask_paths
        if (p.parent / "crop.png").exists()
    )
    page = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<title>V4.1 — Kết quả thực tế</title><style>
body{{font:17px system-ui;max-width:1100px;margin:45px auto;padding:20px;
background:#f4f6f3;color:#18362b}}
article{{background:white;padding:24px;margin:20px 0;border-radius:15px}}
img{{max-width:46%;vertical-align:top;margin:1%}}a{{color:#135b42}}p{{line-height:1.6}}
</style><h1>Food Recognition V4.1</h1><p>Bản thử nghiệm thực tế với 10 món,
400 ảnh Train và 100 ảnh Validation. Bốn epoch CPU, một seed.
Kết quả chưa đại diện cho 101 lớp. Official Test được bảo vệ.</p>
<p><a href="http://127.0.0.1:8514">Mở demo đang chạy</a> ·
<a href="reports/v4.1/fast/report.md">Báo cáo kỹ thuật</a></p>
{charts}<h1>Phân vùng thử nghiệm</h1>
<p>Pseudo-mask tự động, chưa có Ground Truth.
Ví dụ salad còn giữ món phía sau. Chưa nghiệm thu chất lượng phân vùng.</p>{previews}</html>"""
    Path("Ket-qua-V41.html").write_text(page, encoding="utf8")
    tracker = read("reports/v4.1/progress_tracker.json")
    for row in tracker:
        if row["phase"] in {1, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14}:
            row.update(status="PARTIAL", report="fast/report.md")
            row["local_evidence"] = "fast/metrics.json"
    atomic_write_json(Path("reports/v4.1/progress_tracker.json"), tracker)
    with Path("reports/v4.1/progress_tracker.md").open("a", encoding="utf8") as f:
        f.write(
            "\n\nMốc tiếp tục tự động hiện tại xem [fast/report.md](fast/report.md). "
            "Có ba CNN demo thực, mask DINO/SAM và giao diện chạy được. "
            "Các trạng thái BLOCKED cũ được xem theo phạm vi thực nghiệm chính thức. "
            "Toàn dự án vẫn PARTIAL.\n"
        )
    refs = [Path(p) for p in SOURCE] + [
        p for p in REPORT.glob("*.json") if p.name != "artifact_registry.json"
    ]
    refs += [WORK / name / "export.json" for name in MODELS]
    refs += [WORK / "comparison.json", WORK / "visual_audit.json"]
    refs += mask_paths + [Path("Ket-qua-V41.html")]
    atomic_write_json(
        REPORT / "artifact_registry.json", {p.as_posix(): digest(p) for p in refs if p.is_file()}
    )
    print(REPORT / "report.md")


if __name__ == "__main__":
    main()
