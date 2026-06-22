import streamlit as st

def get_best_model_name(state: dict) -> str:
    return state.get("best_model", "Logistic Regression")

def get_metrics_mapping(state: dict) -> dict:
    return state.get("metrics", {})

def normalize_model_name(name: str) -> str:
    return name

def inject_global_styles():
    st.markdown("""
    <style>
    .hero-card {
        background-color: #1E1E1E;
        padding: 1.2rem;
        border-radius: 0.5rem;
        color: white;
    }
    .model-badge {
        background-color: #FF4B4B;
        padding: 0.3rem 0.6rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .info-card {
        padding: 0.8rem;
        border-left: 4px solid #FF4B4B;
        background-color: rgba(255, 75, 75, 0.1);
    }
    </style>
    """, unsafe_allow_html=True)

def render_section_title(title: str, subtitle: str = ""):
    st.title(title)
    if subtitle:
        st.markdown(f"*{subtitle}*")

def render_model_badge(model_name: str, is_main: bool = False):
    if is_main:
        st.markdown(f'<span class="model-badge">⭐ MAIN MODEL: {model_name}</span>', unsafe_allow_html=True)
    else:
        st.markdown(f'<span style="background-color: #444; color: #fff; padding: 0.3rem 0.6rem; border-radius: 0.25rem; font-size: 0.8rem;">{model_name}</span>', unsafe_allow_html=True)

def get_models_mapping(state: dict) -> dict:
    import joblib
    import os
    models = {}
    model_files = {
        "Logistic Regression": "models/logistic_regression_model.pkl",
        "Multinomial Naive Bayes": "models/multinomial_naive_bayes_model.pkl",
        "Random Forest": "models/random_forest_model.pkl",
        "Linear SVM": "models/linear_svm_model.pkl",
        "Ensemble Voting (LR+RF+NB)": "models/ensemble_voting_model.pkl"
    }
    for name, path in model_files.items():
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models

def get_value(state: dict, *keys, default=None):
    import joblib
    import os
    if "vectorizer" in keys or "tfidf" in keys or "tfidf_vectorizer" in keys:
        if os.path.exists("models/tfidf_vectorizer.pkl"):
            return joblib.load("models/tfidf_vectorizer.pkl")
    return default

def get_dataframe(state: dict):
    import pandas as pd
    import os
    if os.path.exists("data/Fake.csv") and os.path.exists("data/True.csv"):
        fake = pd.read_csv("data/Fake.csv")
        true = pd.read_csv("data/True.csv")
        fake["label"] = 0
        true["label"] = 1
        return pd.concat([fake, true], ignore_index=True)
    return pd.DataFrame()

def get_figures_mapping(state: dict) -> dict:
    return {}

def get_text_column(df) -> str:
    if df is not None and "text" in df.columns:
        return "text"
    return ""