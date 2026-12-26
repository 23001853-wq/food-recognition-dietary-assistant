"""Launch the local 101-class v4.3 classifier with five suggestions and a doubt warning."""

import hashlib
import json

import streamlit as st

from food_assistant.config import PROJECT_ROOT
from food_assistant.domain.errors import AppError
from food_assistant.services.image_service import ImageService
from food_assistant.v41.demo import examples, load_demo, rank, references
from food_assistant.v41.inventory import digest

SETTINGS = json.loads((PROJECT_ROOT / "configs/v43/demo.json").read_text(encoding="utf-8"))
EXPORT = PROJECT_ROOT / SETTINGS["export"]
NUTRIENTS = (
    ("Năng lượng", "kcal_per_100g", "kcal"),
    ("Đạm", "protein_per_100g", "g"),
    ("Carbohydrate", "carbohydrate_per_100g", "g"),
    ("Chất béo", "fat_per_100g", "g"),
)

st.set_page_config(page_title="Món gì đây? · Food-101", page_icon="🍽️", layout="centered")


@st.cache_resource(show_spinner="Đang mở mô hình…")
def _load(version):
    if digest(EXPORT / "best.pth") != SETTINGS["best_sha256"]:
        raise ValueError("Model differs from the frozen selection")
    bundle = load_demo(EXPORT)
    source = dict(bundle[0], raw=SETTINGS["raw"], manifest=SETTINGS["samples"])
    return bundle, examples(source), references(PROJECT_ROOT / SETTINGS["nutrition"])


def _name(key):
    return catalog.get(key, {}).get("display_name_vi") or key.replace("_", " ").title()


def _next_sample():
    keys = list(samples)
    st.session_state.sample = keys[(keys.index(st.session_state.sample) + 1) % len(keys)]


st.caption("FOOD-101   /   V4.3   ·   101 MÓN")
st.title("Món gì đây?")
try:
    bundle, samples, catalog = _load((EXPORT / "export.json").stat().st_mtime_ns)
except FileNotFoundError:
    st.info("Chưa đủ tệp mô hình hoặc ảnh mẫu trên máy.")
    st.stop()
except (KeyError, ValueError, RuntimeError, OSError):
    st.error("Không thể xác minh mô hình hoặc dữ liệu tham chiếu. Dự đoán đã dừng.")
    st.stop()

labels = bundle[0]["labels"]
st.write(f"Thử một ảnh mẫu hoặc tải ảnh của bạn. Mô hình nhận biết {len(labels)} món.")
panes = st.columns(2)
with panes[0]:
    upload = st.file_uploader("Ảnh của bạn", type=("jpg", "jpeg", "png"))
    if upload:
        data, mime = upload.getvalue(), upload.type
    elif samples:
        chosen = st.selectbox("Ảnh mẫu", list(samples), format_func=_name, key="sample")
        st.button("Thử ảnh tiếp theo →", on_click=_next_sample, width="stretch")
        data, mime = samples[chosen].read_bytes(), "image/jpeg"
    else:
        st.info("Chọn ảnh JPEG hoặc PNG để bắt đầu.")
        st.stop()
    try:
        image = ImageService().validate_and_decode(data, mime)
    except AppError as exc:
        st.error(exc.message)
        st.stop()
    st.image(image, width="stretch")

scores = rank(image, bundle, SETTINGS["top_k"])
confident = scores[0][1] >= SETTINGS["confident_from"]
with panes[1], st.container(border=True):
    st.caption("DỰ ĐOÁN TỪ ẢNH")
    if confident:
        st.subheader(_name(scores[0][0]))
    else:
        st.subheader(f"Có thể là {_name(scores[0][0])}")
        st.warning("Mô hình không chắc. Hãy xem cả 5 gợi ý và tự chọn món đúng ở bên dưới.")
    for key, score in scores:
        st.progress(score, text=f"{_name(key)} · {score:.1%}")
    st.caption("Món ngoài danh sách vẫn có thể nhận điểm cao.")
    if not upload:
        st.caption(f"Nhãn gốc của ảnh mẫu · {_name(chosen)}")

st.divider()
st.subheader("Dinh dưỡng tham khảo")
suggested = [key for key, _ in scores]
selected = st.selectbox(
    "Chọn món đúng để tra cứu",
    suggested + [key for key in labels if key not in suggested],
    index=0 if confident else None,
    placeholder="Chọn món đúng",
    format_func=_name,
    key=f"recipe_{hashlib.sha256(data).hexdigest()}",
)
profile = catalog.get(selected)
if selected is None:
    st.info("Mô hình không chắc nên chưa hiện dinh dưỡng. Hãy chọn món đúng trước.")
elif profile is None:
    st.info(f"{_name(selected)} chưa có dữ liệu dinh dưỡng đã kiểm duyệt.")
else:
    st.caption("Giá trị cho 100 g theo công thức tham chiếu. Khối lượng trong ảnh chưa được đo.")
    for column, (label, field, unit) in zip(st.columns(len(NUTRIENTS)), NUTRIENTS, strict=True):
        column.metric(label, f"{profile[field] or '—'} {unit}")
    if profile["note"]:
        st.write(profile["note"])
    st.caption(f"[{profile['source_name']} · {profile['name']}]({profile['provenance_url']})")

with st.expander("Phạm vi mô hình"):
    st.write(" · ".join(map(_name, labels)))
    st.caption(
        f"EfficientNet-B0 · đúng {SETTINGS['test_accuracy']:.1%} trên 25.184 ảnh test của "
        f"bản chia v4.3-r1. Cảnh báo khi điểm cao nhất dưới {SETTINGS['confident_from']:.0%}. "
        "Ảnh mẫu lấy từ tập val, mô hình không học trực tiếp từ chúng."
    )
