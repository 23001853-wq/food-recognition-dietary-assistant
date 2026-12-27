import base64

import streamlit as st


def render_predictions(result, doubtful=False):
    st.subheader("Kết quả dự đoán" + (" — MOCK" if result["is_mock"] else ""))
    if doubtful:
        st.warning("Mô hình không chắc. Hãy xem các gợi ý và tự chọn món đúng ở bên dưới.")
    st.dataframe(
        [
            {"Món": p["display_name_vi"], "Điểm xếp hạng": format(p["score"], ".9g")}
            for p in result["predictions"]
        ],
        hide_index=True,
    )
    st.caption("Score dùng để xếp hạng; chưa phải xác suất đã hiệu chuẩn.")


def render_explanation(found):
    """Report image quality and where the model looked."""
    if found["dark"]:
        st.warning("Ảnh khá tối nên kết quả có thể kém chính xác. Nên chụp lại ở nơi sáng hơn.")
    if found["denoised"]:
        st.info("Ảnh có nhiễu nên đã được lọc bằng Median 3×3 trước khi nhận diện.")
    with st.expander("Mô hình nhìn vào đâu?"):
        st.image(base64.b64decode(found["overlay_png"]), width=320)
        st.caption("Grad-CAM: vùng càng đỏ càng ảnh hưởng nhiều đến món được xếp đầu tiên.")
        quality = found["quality"]
        st.caption(
            f"Độ sáng {quality['brightness']:.0f}/255 · Độ nét {quality['sharpness']:.0f} · "
            f"Tương phản {quality['contrast']:.0f}"
        )
