import streamlit as st
from pages._ui import render_section_title

def render(state: dict) -> None:
    st.markdown("""
        <div class="hero-card" style="text-align: center; margin-bottom: 2rem;">
            <h1 style="font-size: 3rem; margin-bottom: 0;">FAKE NEWS DETECTION</h1>
            <h3 style="color: #FF4B4B;">Using Data Mining Techniques</h3>
        </div>
    """, unsafe_allow_html=True)

    render_section_title("🔍 Project Overview", "A Data Mining Approach for Fake News Detection")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 Objectives
        * Xây dựng hệ thống học máy nhận diện tin giả dựa trên văn bản.
        * Áp dụng kỹ thuật tiền xử lý văn bản NLP và trích xuất đặc trưng **TF-IDF**.
        * So sánh hiệu năng của các mô hình Machine Learning truyền thống.
        * Tạo Dashboard tương tác thân thiện để demo kết quả.
        """)
        
    with col2:
        st.markdown("""
        ### 🤖 Models Used
        1. **Logistic Regression** *(⭐ Main Model)*
        2. Multinomial Naive Bayes
        3. Random Forest
        4. Linear SVM
        
        *Lưu ý: Dự án tập trung hoàn toàn vào ML truyền thống, KHÔNG sử dụng Deep Learning.*
        """)

    st.info("👈 Sử dụng Menu bên trái để tiến hành quá trình Khám phá dữ liệu, Huấn luyện và Trải nghiệm mô hình.")