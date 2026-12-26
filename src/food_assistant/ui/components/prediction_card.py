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
