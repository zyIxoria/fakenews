from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from pages._ui import (
    get_best_model_name,
    get_models_mapping,
    get_value,
    normalize_model_name,
    render_model_badge,
    render_section_title,
)


# ─── Sample Data ──────────────────────────────────────────────────────────────
SAMPLE_ARTICLES = {
    "📰 Tin thật — Kinh tế (Reuters)": {
        "text": (
            "The Federal Reserve announced on Wednesday that it would hold interest rates steady, "
            "citing continued progress on inflation while acknowledging uncertainty in the global "
            "economic outlook. Fed Chair Jerome Powell noted that the committee remains data-dependent "
            "and will adjust policy as needed based on incoming economic indicators."
        ),
        "expected": "Real News",
        "category": "Economy",
    },
    "📰 Tin thật — Chính trị (AP News)": {
        "text": (
            "The Senate passed a bipartisan infrastructure bill with a vote of 69-30, sending the "
            "legislation to the House for consideration. The bill includes funding for roads, bridges, "
            "broadband internet, and water systems, representing one of the largest federal investments "
            "in infrastructure in decades."
        ),
        "expected": "Real News",
        "category": "Politics",
    },
    "🚨 Tin giả — Thuyết âm mưu": {
        "text": (
            "BREAKING: Scientists have CONFIRMED that the government has been secretly adding "
            "mind-control chemicals to tap water for the past 20 years! A whistleblower leaked "
            "documents proving that major corporations are behind this massive conspiracy to control "
            "the population! Share before they delete this!"
        ),
        "expected": "Fake News",
        "category": "Conspiracy",
    },
    "🚨 Tin giả — Giật tít": {
        "text": (
            "EXPOSED: Hollywood celebrities caught in MASSIVE scandal involving secret underground "
            "networks! LEAKED footage shows shocking rituals that will leave you SPEECHLESS! The "
            "mainstream media is trying to cover this up but the truth cannot be hidden any longer! "
            "Click to see the evidence they don't want you to see!"
        ),
        "expected": "Fake News",
        "category": "Entertainment",
    },
    "📰 Tin thật — Y tế (WHO)": {
        "text": (
            "The World Health Organization reported that global vaccination rates have reached "
            "unprecedented levels, with over 5 billion doses administered worldwide. WHO Director-General "
            "emphasized the importance of equitable vaccine distribution and called on wealthier nations "
            "to increase support for developing countries in their vaccination efforts."
        ),
        "expected": "Real News",
        "category": "Health",
    },
}


# ─── Helper Functions ─────────────────────────────────────────────────────────
def _get_vectorizer(state: Any) -> Any:
    return get_value(
        state,
        "vectorizer",
        "tfidf_vectorizer",
        "tfidf",
        "feature_extractor",
        "pipeline",
        "text_pipeline",
        default=None,
    )


def _to_text_label(value: Any) -> str:
    text = str(value).strip().lower()
    if text in {"1", "real", "true", "real news", "genuine"}:
        return "Real News"
    if text in {"0", "fake", "false", "fake news", "spam"}:
        return "Fake News"
    try:
        if float(value) >= 0.5:
            return "Real News"
    except Exception:
        pass
    return "Fake News"


def _predict_with_model(model: Any, text: str, vectorizer: Any) -> dict:
    """Predict and return detailed result dict with label, confidence, and probabilities."""
    raw_input = [text]
    result = {
        "label": "Fake News",
        "confidence": 0.5,
        "prob_fake": 0.5,
        "prob_real": 0.5,
        "method": "model",
    }

    def _try_predict(input_value: Any) -> dict | None:
        try:
            prediction = model.predict(input_value)
            predicted = prediction[0]
            label = _to_text_label(predicted)
            confidence = 0.5
            prob_fake = 0.5
            prob_real = 0.5

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_value)
                if hasattr(model, "classes_"):
                    classes = list(getattr(model, "classes_"))
                    # Get index for class 1 (Real)
                    if 1 in classes:
                        real_idx = classes.index(1)
                    elif "1" in classes:
                        real_idx = classes.index("1")
                    else:
                        real_idx = 1 if len(classes) > 1 else 0
                    fake_idx = 1 - real_idx
                    prob_real = float(probabilities[0][real_idx])
                    prob_fake = float(probabilities[0][fake_idx])
                    confidence = max(prob_real, prob_fake)
                else:
                    confidence = float(probabilities[0].max())
                    prob_real = float(probabilities[0][1]) if probabilities.shape[1] > 1 else confidence
                    prob_fake = 1.0 - prob_real
            elif hasattr(model, "decision_function"):
                scores = model.decision_function(input_value)
                score = float(scores[0] if hasattr(scores, "__len__") else scores)
                confidence = 1.0 / (1.0 + pow(2.718281828, -abs(score)))
                if score >= 0:
                    prob_real = confidence
                    prob_fake = 1.0 - confidence
                else:
                    prob_fake = confidence
                    prob_real = 1.0 - confidence

            return {
                "label": label,
                "confidence": max(0.0, min(confidence, 1.0)),
                "prob_fake": max(0.0, min(prob_fake, 1.0)),
                "prob_real": max(0.0, min(prob_real, 1.0)),
                "method": "model",
            }
        except Exception:
            return None

    # Try raw input first (for pipeline models)
    r = _try_predict(raw_input)
    if r is not None:
        return r

    # Try with vectorizer
    if vectorizer is not None and hasattr(vectorizer, "transform"):
        try:
            transformed = vectorizer.transform(raw_input)
            r = _try_predict(transformed)
            if r is not None:
                return r
        except Exception:
            pass

    # Heuristic fallback
    fake_signals = ["shocking", "breaking", "hoax", "fake", "unbelievable", "exposed", "claim", "conspiracy"]
    real_signals = ["official", "according", "report", "announced", "confirmed", "statement", "data", "research"]
    lowered = text.lower()
    fake_score = sum(1 for token in fake_signals if token in lowered)
    real_score = sum(1 for token in real_signals if token in lowered)

    if fake_score > real_score:
        result = {"label": "Fake News", "confidence": 0.68, "prob_fake": 0.68, "prob_real": 0.32, "method": "heuristic"}
    elif real_score > fake_score:
        result = {"label": "Real News", "confidence": 0.68, "prob_fake": 0.32, "prob_real": 0.68, "method": "heuristic"}
    else:
        result = {"label": "Fake News", "confidence": 0.52, "prob_fake": 0.52, "prob_real": 0.48, "method": "heuristic"}

    return result


def _render_prediction_result(result: dict, model_name: str) -> None:
    """Render the main prediction result card."""
    label = result["label"]
    confidence = result["confidence"]
    is_fake = label == "Fake News"

    icon = "⚠️" if is_fake else "✅"
    color = "#FF4B4B" if is_fake else "#28a745"
    bg_color = "rgba(255, 75, 75, 0.08)" if is_fake else "rgba(40, 167, 69, 0.08)"
    border_color = "rgba(255, 75, 75, 0.35)" if is_fake else "rgba(40, 167, 69, 0.35)"

    st.markdown(f"""
    <div style="
        background: {bg_color};
        border: 2px solid {border_color};
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        margin: 16px 0;
    ">
        <div style="font-size: 3rem;">{icon}</div>
        <div style="
            font-size: 1.8rem;
            color: {color};
            font-weight: 800;
            margin: 8px 0;
            letter-spacing: -0.01em;
        ">{label.upper()}</div>
        <div style="color: #64748b; font-size: 0.92rem; margin-top: 8px;">
            Model: <strong>{model_name}</strong> &nbsp;·&nbsp; Confidence: <strong>{confidence*100:.1f}%</strong>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _render_probability_bars(result: dict) -> None:
    """Render probability breakdown."""
    c1, c2 = st.columns(2)
    with c1:
        st.metric("❌ Xác suất Fake", f"{result['prob_fake']*100:.1f}%")
        st.progress(result['prob_fake'])
    with c2:
        st.metric("✅ Xác suất Real", f"{result['prob_real']*100:.1f}%")
        st.progress(result['prob_real'])


def _render_explainability(model: Any, vectorizer: Any, text: str) -> None:
    """Extract and display top influential words for the prediction."""
    if not hasattr(vectorizer, "transform") or not hasattr(vectorizer, "get_feature_names_out"):
        return
        
    try:
        import numpy as np
        import pandas as pd
        import plotly.express as px
        
        # Transform input text
        X = vectorizer.transform([text])
        feature_names = vectorizer.get_feature_names_out()
        
        weights = None
        
        # Linear Models
        if hasattr(model, "coef_"):
            # Lấy bộ trọng số cho class 1 (giả sử 1 là Real, 0 là Fake)
            coef = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
            
            # Chỉ xét những feature xuất hiện trong text
            active_features = X.nonzero()[1]
            # Tính impact = coef * TF-IDF_value
            weights = [(feature_names[idx], float(coef[idx] * X[0, idx])) for idx in active_features]
            
            # Sắp xếp theo giá trị tuyệt đối giảm dần
            weights.sort(key=lambda x: abs(x[1]), reverse=True)
            top_weights = weights[:10]
            
            if not top_weights:
                return
                
            df = pd.DataFrame(top_weights, columns=["Từ khóa", "Trọng số"])
            # Trọng số > 0 (Real), Trọng số < 0 (Fake)
            df["Xu hướng"] = df["Trọng số"].apply(lambda x: "Hướng về Real News" if x > 0 else "Hướng về Fake News")
            color_discrete_map = {"Hướng về Real News": "#28a745", "Hướng về Fake News": "#FF4B4B"}
            
            fig = px.bar(
                df, x="Trọng số", y="Từ khóa", orientation='h', color="Xu hướng", 
                color_discrete_map=color_discrete_map,
                title="Top các từ khóa quyết định (Linear Models)"
            )
            
        # Tree Models (Feature Importances)
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            active_features = X.nonzero()[1]
            # Lấy mức độ quan trọng chung của các từ xuất hiện trong văn bản
            weights = [(feature_names[idx], float(importances[idx])) for idx in active_features]
            
            weights.sort(key=lambda x: abs(x[1]), reverse=True)
            top_weights = weights[:10]
            
            if not top_weights:
                return
                
            df = pd.DataFrame(top_weights, columns=["Từ khóa", "Độ quan trọng"])
            fig = px.bar(
                df, x="Độ quan trọng", y="Từ khóa", orientation='h',
                title="Top các từ khóa quan trọng (Tree Models)",
                color_discrete_sequence=["#3b82f6"]
            )
        else:
            return
            
        st.markdown("---")
        st.markdown("### 🔍 Phân tích nguyên nhân (Explainability)")
        st.markdown("Biểu đồ bên dưới thể hiện các từ khóa trong bài viết có trọng số/độ quan trọng cao nhất tác động đến quyết định của mô hình.")
        
        fig.update_layout(yaxis={'categoryorder':'total ascending'}, margin=dict(l=0, r=0, t=40, b=0), height=350)
        st.plotly_chart(fig, use_container_width=True)
            
    except Exception as e:
        st.caption(f"ℹ️ Không thể phân tích trọng số cho mô hình này. Lỗi: {e}")


def _render_lime_explanation(model: Any, vectorizer: Any, text: str) -> None:
    """Render LIME explainability HTML."""
    
    # LinearSVC doesn't have predict_proba by default unless calibrated. LIME needs probas.
    # We can handle it by using a fallback wrapper if predict_proba is missing but decision_function exists.
    try:
        from lime.lime_text import LimeTextExplainer
        import streamlit.components.v1 as components
        import numpy as np
        
        def predictor(texts):
            matrix = vectorizer.transform(texts)
            if hasattr(model, "predict_proba"):
                return model.predict_proba(matrix)
            elif hasattr(model, "decision_function"):
                scores = model.decision_function(matrix)
                # Convert scores to probabilities using sigmoid
                prob_real = 1.0 / (1.0 + np.exp(-scores))
                # Ensure it's a 2D array [prob_fake, prob_real]
                if prob_real.ndim == 1:
                    prob_fake = 1.0 - prob_real
                    return np.vstack((prob_fake, prob_real)).T
                else:
                    return prob_real
            else:
                raise ValueError("Model must have predict_proba or decision_function")
            
        st.markdown("---")
        st.markdown("### 🪄 XAI: Giải thích bằng LIME (Local Interpretable Model-agnostic Explanations)")
        st.markdown("Báo cáo dưới đây bôi màu trực tiếp lên văn bản. **Màu Cam** ủng hộ Fake News, **Màu Xanh** ủng hộ Real News.")
        
        with st.spinner("Đang chạy LIME Explainer..."):
            # The indices depend on model classes. Let's assume 0=Fake, 1=Real.
            class_names = ['Fake News', 'Real News']
            explainer = LimeTextExplainer(class_names=class_names)
            
            exp = explainer.explain_instance(text, predictor, num_features=15)
            html = exp.as_html()
            components.html(html, height=450, scrolling=True)
            
    except Exception as e:
        st.caption(f"ℹ️ Không thể chạy LIME Explainer. Lỗi: {e}")


def _render_all_models_comparison(text: str, models: dict, vectorizer: Any, metrics: dict, selected_model: str) -> None:
    """Run prediction on all models and show comparison table + chart."""
    st.markdown("---")
    st.subheader("📊 So sánh kết quả giữa tất cả Models")
    st.markdown("Cùng một đoạn văn bản đầu vào, mỗi model sẽ cho ra kết quả khác nhau. Bảng dưới so sánh chi tiết.")

    all_results = []
    for name in ["Logistic Regression", "Multinomial Naive Bayes", "Random Forest", "Linear SVM", "Ensemble Voting (LR+RF+NB)"]:
        model = models.get(name)
        if model is not None:
            res = _predict_with_model(model, text, vectorizer)
            # Lấy training metrics nếu có
            model_metrics = metrics.get(name, {})
            all_results.append({
                "Model": name,
                "Prediction": res["label"],
                "Confidence": res["confidence"],
                "P(Fake)": res["prob_fake"],
                "P(Real)": res["prob_real"],
                "Train Accuracy": model_metrics.get("accuracy", None),
                "Train F1": model_metrics.get("f1_score", None),
                "Train Precision": model_metrics.get("precision", None),
                "Train Recall": model_metrics.get("recall", None),
                "Train Loss": model_metrics.get("loss", None),
                "is_selected": name == selected_model,
            })

    if not all_results:
        st.warning("Chưa có model nào được train. Vui lòng chuyển sang tab **Model Training** trước.")
        return

    df = pd.DataFrame(all_results)

    # ── Bảng so sánh ──
    display_df = pd.DataFrame({
        "Model": df["Model"],
        "Dự đoán": df["Prediction"],
        "Độ tin cậy": df["Confidence"].map(lambda x: f"{x*100:.1f}%"),
        "P(Fake)": df["P(Fake)"].map(lambda x: f"{x*100:.1f}%"),
        "P(Real)": df["P(Real)"].map(lambda x: f"{x*100:.1f}%"),
        "Accuracy": df["Train Accuracy"].map(lambda x: f"{x*100:.2f}%" if x is not None else "—"),
        "Precision": df["Train Precision"].map(lambda x: f"{x*100:.2f}%" if x is not None else "—"),
        "Recall": df["Train Recall"].map(lambda x: f"{x*100:.2f}%" if x is not None else "—"),
        "F1 Score": df["Train F1"].map(lambda x: f"{x*100:.2f}%" if x is not None else "—"),
    })

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # ── Biểu đồ so sánh ──
    tab_chart1, tab_chart2 = st.tabs(["📊 Confidence & Probability", "📈 Training Metrics"])

    with tab_chart1:
        # Confidence chart
        colors = ['#FF4B4B' if r["is_selected"] else '#1f77b4' for r in all_results]
        prediction_icons = ['❌ Fake' if r["Prediction"] == "Fake News" else '✅ Real' for r in all_results]

        fig = go.Figure()

        fig.add_trace(go.Bar(
            name="P(Fake)",
            x=df["Model"],
            y=df["P(Fake)"],
            marker_color="rgba(255, 75, 75, 0.7)",
            text=[f"{v*100:.1f}%" for v in df["P(Fake)"]],
            textposition="auto",
            textfont=dict(size=11),
        ))

        fig.add_trace(go.Bar(
            name="P(Real)",
            x=df["Model"],
            y=df["P(Real)"],
            marker_color="rgba(40, 167, 69, 0.7)",
            text=[f"{v*100:.1f}%" for v in df["P(Real)"]],
            textposition="auto",
            textfont=dict(size=11),
        ))

        fig.update_layout(
            barmode="group",
            title="Phân bố xác suất dự đoán của từng Model",
            yaxis_title="Probability",
            template="plotly_white",
            font=dict(family="Inter, sans-serif", size=12),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=60, b=40),
            bargap=0.25,
            bargroupgap=0.1,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Show prediction result per model
        st.markdown("**Kết quả dự đoán từng model:**")
        pred_cols = st.columns(len(all_results))
        for col, r in zip(pred_cols, all_results):
            with col:
                is_fake = r["Prediction"] == "Fake News"
                icon = "❌" if is_fake else "✅"
                color = "#FF4B4B" if is_fake else "#28a745"
                border = "rgba(255,75,75,0.3)" if is_fake else "rgba(40,167,69,0.3)"
                bg = "rgba(255,75,75,0.05)" if is_fake else "rgba(40,167,69,0.05)"
                selected_marker = " ⭐" if r["is_selected"] else ""

                st.markdown(f"""
                <div style="
                    background: {bg};
                    border: 1px solid {border};
                    border-radius: 10px;
                    padding: 12px;
                    text-align: center;
                    height: 160px;
                    display: flex;
                    flex-direction: column;
                    align-items: center;
                    justify-content: center;
                ">
                    <div style="font-size: 0.75rem; color: #64748b; margin-bottom: 4px; height: 32px; display: flex; align-items: center;">{r['Model']}{selected_marker}</div>
                    <div style="font-size: 1.5rem;">{icon}</div>
                    <div style="color: {color}; font-weight: 700; font-size: 0.85rem;">{r['Prediction']}</div>
                    <div style="color: #94a3b8; font-size: 0.78rem;">{r['Confidence']*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

    with tab_chart2:
        # Training metrics comparison
        train_acc = [r["Train Accuracy"] for r in all_results]
        train_f1 = [r["Train F1"] for r in all_results]
        train_prec = [r["Train Precision"] for r in all_results]
        train_rec = [r["Train Recall"] for r in all_results]
        train_loss = [r["Train Loss"] for r in all_results]

        if any(v is not None for v in train_acc):
            fig2 = go.Figure()

            fig2.add_trace(go.Bar(
                name="Accuracy",
                x=df["Model"],
                y=[v if v is not None else 0 for v in train_acc],
                marker_color="#3b82f6",
                text=[f"{v*100:.2f}%" if v is not None else "—" for v in train_acc],
                textposition="outside",
                textfont=dict(size=11),
            ))

            fig2.add_trace(go.Bar(
                name="Precision",
                x=df["Model"],
                y=[v if v is not None else 0 for v in train_prec],
                marker_color="#f59e0b",
                text=[f"{v*100:.2f}%" if v is not None else "—" for v in train_prec],
                textposition="outside",
                textfont=dict(size=11),
            ))

            fig2.add_trace(go.Bar(
                name="Recall",
                x=df["Model"],
                y=[v if v is not None else 0 for v in train_rec],
                marker_color="#10b981",
                text=[f"{v*100:.2f}%" if v is not None else "—" for v in train_rec],
                textposition="outside",
                textfont=dict(size=11),
            ))

            fig2.add_trace(go.Bar(
                name="F1 Score",
                x=df["Model"],
                y=[v if v is not None else 0 for v in train_f1],
                marker_color="#8b5cf6",
                text=[f"{v*100:.2f}%" if v is not None else "—" for v in train_f1],
                textposition="outside",
                textfont=dict(size=11),
            ))

            # Tính y_min an toàn
            all_vals = [v for v in train_acc + train_f1 + train_prec + train_rec if v is not None and v > 0]
            y_min = max(0, min(all_vals) - 0.05) if all_vals else 0

            fig2.update_layout(
                barmode="group",
                title="Chỉ số đánh giá mô hình (trên tập Test)",
                yaxis_title="Score",
                template="plotly_white",
                font=dict(family="Inter, sans-serif", size=12),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                yaxis=dict(range=[y_min, 1.02]),
                margin=dict(t=60, b=40),
                bargap=0.25,
                bargroupgap=0.08,
            )
            st.plotly_chart(fig2, use_container_width=True)

            # Loss comparison
            if any(v is not None for v in train_loss):
                fig3 = go.Figure(data=[go.Bar(
                    x=df["Model"],
                    y=[v if v is not None else 0 for v in train_loss],
                    marker_color=['#FF4B4B' if r["is_selected"] else '#f59e0b' for r in all_results],
                    text=[f"{v:.4f}" if v is not None else "—" for v in train_loss],
                    textposition="outside",
                    textfont=dict(size=11),
                )])
                fig3.update_layout(
                    title="Log Loss (Cross-Entropy) — Càng thấp càng tốt",
                    yaxis_title="Log Loss",
                    template="plotly_white",
                    font=dict(family="Inter, sans-serif", size=12),
                    margin=dict(t=60, b=40),
                    yaxis=dict(rangemode="tozero"),
                    bargap=0.3,
                )
                st.plotly_chart(fig3, use_container_width=True)

            # Model explanation
            st.markdown("---")
            st.markdown("### 💡 Giải thích chỉ số")
            st.markdown("""
            | Chỉ số | Ý nghĩa | Tốt khi |
            |--------|---------|---------|
            | **Accuracy** | Tỷ lệ dự đoán đúng trên tổng số | Càng cao càng tốt (max = 1.0) |
            | **Precision** | Trong các mẫu dự đoán Positive, bao nhiêu % thực sự đúng | Càng cao càng tốt (max = 1.0) |
            | **Recall** | Trong các mẫu thực sự Positive, bao nhiêu % được phát hiện | Càng cao càng tốt (max = 1.0) |
            | **F1 Score** | Trung bình điều hòa của Precision & Recall | Càng cao càng tốt (max = 1.0) |
            | **Log Loss** | Đo mức "sai" của xác suất dự đoán | Càng thấp càng tốt (min = 0) |
            | **P(Fake) / P(Real)** | Xác suất model gán cho mỗi lớp trên input hiện tại | Tổng = 100% |
            """)
        else:
            st.info("Chưa có dữ liệu training metrics. Vui lòng train model trước ở tab **Model Training**.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN RENDER
# ═══════════════════════════════════════════════════════════════════════════════
def render(state: Any) -> None:
    """Render the interactive prediction demo page."""
    render_section_title(
        "🔮 Prediction Demo",
        "Nhập hoặc chọn bài báo mẫu, chọn model phân loại, và xem kết quả dự đoán chi tiết kèm so sánh giữa các models.",
    )

    models = get_models_mapping(state)
    best_model = normalize_model_name(get_best_model_name(state))
    vectorizer = _get_vectorizer(state)
    metrics = state.get("metrics", {})

    available_models = [
        "Logistic Regression",
        "Multinomial Naive Bayes",
        "Random Forest",
        "Linear SVM",
        "Ensemble Voting (LR+RF+NB)",
    ]
    model_options = [model for model in available_models if model in models] or available_models

    # ── Model selection ──
    col_model, col_info = st.columns([1, 1])
    with col_model:
        selected_model = st.selectbox(
            "🤖 Chọn model phân loại",
            options=model_options,
            index=model_options.index("Logistic Regression") if "Logistic Regression" in model_options else 0,
            help="Logistic Regression là model chính được sử dụng mặc định.",
        )
    with col_info:
        render_model_badge(selected_model, is_main=(selected_model == "Logistic Regression"))
        if selected_model in metrics:
            m = metrics[selected_model]
            st.caption(
                f"📊 Accuracy: **{m.get('accuracy', 0)*100:.2f}%** · "
                f"Precision: **{m.get('precision', 0)*100:.2f}%** · "
                f"Recall: **{m.get('recall', 0)*100:.2f}%** · "
                f"F1: **{m.get('f1_score', 0)*100:.2f}%**"
            )

    st.markdown("---")

    # ── 2 Tabs: Demo mẫu vs Nhập thủ công ──
    tab_demo, tab_manual = st.tabs(["📋 Dữ liệu mẫu (Demo)", "✍️ Nhập dữ liệu"])

    # ────────────────────────────────────────────────
    # TAB 1: DỮ LIỆU MẪU
    # ────────────────────────────────────────────────
    with tab_demo:
        st.markdown("Chọn một bài báo mẫu để thử nghiệm. Hệ thống sẽ tự động phân loại bài viết là **Fake** hay **Real**.")

        sample_choice = st.selectbox(
            "📰 Chọn bài báo mẫu:",
            list(SAMPLE_ARTICLES.keys()),
            index=0,
        )

        sample = SAMPLE_ARTICLES[sample_choice]

        # Show sample info
        col_text, col_meta = st.columns([3, 1])
        with col_meta:
            expected_color = "#28a745" if sample["expected"] == "Real News" else "#FF4B4B"
            st.markdown(f"""
            <div style="
                background: rgba(100, 116, 139, 0.08);
                border: 1px solid rgba(100, 116, 139, 0.2);
                border-radius: 10px;
                padding: 14px;
                margin-top: 8px;
            ">
                <div style="font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.08em;">Expected</div>
                <div style="color: {expected_color}; font-weight: 700; font-size: 1rem; margin: 4px 0;">{sample['expected']}</div>
                <div style="font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 8px;">Category</div>
                <div style="color: #334155; font-weight: 600;">{sample['category']}</div>
            </div>
            """, unsafe_allow_html=True)

        with col_text:
            st.text_area(
                "Nội dung bài báo mẫu:",
                value=sample["text"],
                height=150,
                disabled=True,
                key="demo_text_preview",
            )

        demo_predict = st.button("🔮 Phân loại bài báo mẫu", type="primary", use_container_width=True, key="demo_predict_btn")

        if demo_predict:
            model = models.get(selected_model)
            result = _predict_with_model(model, sample["text"].strip(), vectorizer)

            _render_prediction_result(result, selected_model)

            # Đúng hay sai so với expected?
            is_correct = result["label"] == sample["expected"]
            if is_correct:
                st.success(f"✅ Model dự đoán **đúng**! Expected: {sample['expected']} → Predicted: {result['label']}")
            else:
                st.error(f"❌ Model dự đoán **sai**! Expected: {sample['expected']} → Predicted: {result['label']}")

            _render_probability_bars(result)

            if result["method"] != "heuristic":
                _render_explainability(model, vectorizer, sample["text"].strip())
                _render_lime_explanation(model, vectorizer, sample["text"].strip())

            if result["method"] == "heuristic":
                st.info("ℹ️ Model chưa được load — đang dùng heuristic fallback. Hãy train model trước.")

            # So sánh tất cả models
            _render_all_models_comparison(sample["text"].strip(), models, vectorizer, metrics, selected_model)

    # ────────────────────────────────────────────────
    # TAB 2: NHẬP THỦ CÔNG
    # ────────────────────────────────────────────────
    with tab_manual:
        st.markdown("Nhập hoặc dán nội dung bài báo bạn muốn kiểm tra. Hệ thống sẽ phân loại và đưa ra đánh giá chi tiết.")

        input_text = st.text_area(
            "📝 Nhập nội dung bài báo:",
            placeholder="Dán nội dung bài báo vào đây để kiểm tra tính xác thực...",
            height=220,
            key="manual_text_input",
        )

        manual_predict = st.button("🔮 Phân loại bài viết", type="primary", use_container_width=True, key="manual_predict_btn")

        if manual_predict:
            if not input_text.strip():
                st.warning("⚠️ Vui lòng nhập nội dung bài báo để phân loại.")
                return

            model = models.get(selected_model)
            result = _predict_with_model(model, input_text.strip(), vectorizer)

            _render_prediction_result(result, selected_model)
            _render_probability_bars(result)

            if result["method"] != "heuristic":
                _render_explainability(model, vectorizer, input_text.strip())
                _render_lime_explanation(model, vectorizer, input_text.strip())

            if result["method"] == "heuristic":
                st.info("ℹ️ Model chưa được load — đang dùng heuristic fallback. Hãy train model trước.")

            # Input preview
            with st.expander("🔤 Xem nội dung đã nhập"):
                st.write(input_text.strip()[:1000])

            # So sánh tất cả models
            _render_all_models_comparison(input_text.strip(), models, vectorizer, metrics, selected_model)

    # ── Footer disclaimer ──
    st.markdown("---")
    st.caption(
        "⚠️ **Lưu ý:** Đây là hệ thống demo phục vụ mục đích học tập. "
        "Kết quả không nên được dùng làm căn cứ duy nhất để xác định tính xác thực của tin tức. "
        "Luôn kiểm chứng thông tin từ nhiều nguồn đáng tin cậy."
    )