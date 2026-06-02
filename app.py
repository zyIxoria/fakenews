import streamlit as st
from utils.pipeline import load_state
from pages import _ui, home, eda, preprocessing, training, evaluation, prediction, about

# 1. Cấu hình trang Streamlit
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Inject CSS
_ui.inject_global_styles()

# 3. Load Application State
state = load_state()

# 4. Sidebar Navigation
st.sidebar.title("📰 Phân loại Tin giả")
st.sidebar.markdown("Đồ án Khai phá Dữ liệu")
st.sidebar.markdown("---")

pages = ["Home", "Dataset & EDA", "Preprocessing", "Model Training", "Evaluation", "Prediction Demo", "About Project"]
selected_page = st.sidebar.radio("Điều hướng", pages)

# 5. Page Routing
if selected_page == "Home":
    home.render(state)
elif selected_page == "Dataset & EDA":
    eda.render(state)
elif selected_page == "Preprocessing":
    preprocessing.render(state)
elif selected_page == "Model Training":
    training.render(state)
elif selected_page == "Evaluation":
    evaluation.render(state)
elif selected_page == "Prediction Demo":
    prediction.render(state)
elif selected_page == "About Project":
    about.render(state)