import streamlit as st
from pages._ui import render_section_title

def render(state: dict) -> None:
    render_section_title("ℹ️ About Project", "Thông tin về dự án và các công nghệ sử dụng.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### Tech Stack
        **Frontend/UI**: 
        * Streamlit, Plotly, HTML/CSS
        
        **Backend/Data Mining**:
        * Python 3
        * Pandas & NumPy
        * Scikit-Learn
        * NLTK
        """)

    with col2:
        st.markdown("""
        ### Conclusion
        Mô hình **Logistic Regression** thể hiện hiệu suất mạnh mẽ và ổn định nhất, đồng thời có tốc độ huấn luyện nhanh, phù hợp cho bài toán khai phá văn bản kích thước lớn với kỹ thuật trích xuất đặc trưng TF-IDF.
        """)

    st.markdown("---")
    st.caption("A University Data Mining Project | Fake News Detection Using Machine Learning")