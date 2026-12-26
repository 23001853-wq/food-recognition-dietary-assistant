"""Launch the local, experimental Food-101 classifier with Streamlit."""

import hashlib

import streamlit as st

from food_assistant.domain.errors import AppError
from food_assistant.services.image_service import ImageService
from food_assistant.v41.demo import DEFAULT_EXPORT, examples, load_demo, rank, references

st.set_page_config(page_title="Món gì đây? · Food-101", page_icon="🍽️", layout="centered")


@st.cache_resource(show_spinner="Đang mở mô hình…")
def _load(version):
    bundle = load_demo()
    return bundle, examples(bundle[0]), references()


def _name(key):
    return catalog.get(key, {}).get("display_name_vi") or key.replace("_", " ").title()


def _next_sample():
    keys = list(samples)
    index = keys.index(st.session_state.sample)
    st.session_state.sample = keys[(index + 1) % len(keys)]


st.caption("FOOD-101   /   V4.1   ·   BẢN THỬ NGHIỆM")
st.title("Món gì đây?")
try:
    bundle, samples, catalog = _load((DEFAULT_EXPORT / "export.json").stat().st_mtime_ns)
except FileNotFoundError:
    st.info("Chưa đủ tệp mô hình hoặc ảnh mẫu trên máy. Hãy tải lại trang sau khi xuất mô hình.")
    st.stop()
except (KeyError, ValueError, RuntimeError, OSError):
    st.error("Không thể xác minh mô hình hoặc dữ liệu tham chiếu. Dự đoán đã dừng.")
    st.stop()

config = bundle[0]
st.write(f"Thử một ảnh mẫu hoặc tải ảnh của bạn để so sánh với {len(config['labels'])} món.")
panes = st.columns(2)
with panes[0]:
    upload = st.file_uploader("Ảnh của bạn", type=("jpg", "jpeg", "png"))
    if upload:
        data, mime = upload.getvalue(), upload.type
    elif samples:
        chosen = st.selectbox(
            "Ảnh mẫu từ tập phát triển", list(samples), format_func=_name, key="sample"
        )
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

with panes[1]:
    with st.container(border=True):
        st.caption("DỰ ĐOÁN TỪ ẢNH")
        scores = rank(image, bundle)
        st.subheader(_name(scores[0][0]))
        for key, score in scores:
            st.progress(score, text=f"{_name(key)} · {score:.1%}")
        st.caption(
            "Điểm thể hiện cách mô hình xếp hạng các món. "
            "Ảnh ngoài danh sách vẫn có thể nhận điểm cao."
        )
    if not upload:
        st.caption(f"Nhãn gốc của ảnh mẫu · {_name(chosen)}")

st.divider()
st.subheader("Dinh dưỡng tham khảo")
selected = st.selectbox(
    "Chọn món đúng để tra cứu",
    [key for key, _ in scores] + [key for key in config["labels"] if key not in dict(scores)],
    format_func=_name,
    key=f"recipe_{hashlib.sha256(data).hexdigest()}",
)
profile = catalog.get(selected)
if profile is None:
    st.info("Món này chưa có dữ liệu dinh dưỡng đã kiểm duyệt.")
else:
    st.caption("Giá trị cho 100 g theo công thức tham chiếu. Khối lượng trong ảnh chưa được đo.")
    nutrients = (
        ("Năng lượng", "kcal_per_100g", "kcal"),
        ("Đạm", "protein_per_100g", "g"),
        ("Carbohydrate", "carbohydrate_per_100g", "g"),
        ("Chất béo", "fat_per_100g", "g"),
    )
    columns = st.columns(len(nutrients))
    for column, (label, field, unit) in zip(columns, nutrients, strict=True):
        column.metric(label, f"{profile[field] or '—'} {unit}")
    if profile["note"]:
        st.write(profile["note"])
    st.caption(f"[{profile['source_name']} · {profile['name']}]({profile['provenance_url']})")

with st.expander("Phạm vi mô hình"):
    st.write(" · ".join(map(_name, config["labels"])))
    st.caption(
        f"{config['model']} · RGB · Mô hình phát triển. "
        "Ảnh mẫu thuộc tập validation nội bộ. Chưa đánh giá trên Test chính thức."
    )
