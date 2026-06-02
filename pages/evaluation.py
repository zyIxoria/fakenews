import streamlit as st
import pandas as pd
import plotly.graph_objects as go

def render(state: dict) -> None:
    st.title("🧪 Model Evaluation & Comparison")
    st.markdown("So sánh hiệu suất của 4 mô hình Machine Learning truyền thống dựa trên Tập kiểm thử (Test Set).")

    metrics = state.get("metrics", {})
    if not metrics:
        st.warning("⚠️ Chưa tìm thấy dữ liệu đánh giá. Vui lòng chuyển sang tab **Model Training** để tiến hành huấn luyện mô hình.")
        return

    # Tiền xử lý dữ liệu cho DataFrame
    data = []
    for model_name, mets in metrics.items():
        data.append({
            "Model": model_name,
            "Accuracy": mets.get("accuracy", 0),
            "Loss": mets.get("loss", 0),
            "F1 Score": mets.get("f1_score", 0)
        })
    df = pd.DataFrame(data)

    st.subheader("📊 Visualizing Performance Metrics")
    st.markdown("Mô hình chính (**Logistic Regression**) được làm nổi bật màu **Đỏ** để dễ dàng so sánh.")

    # Tạo Tabs cho 3 biểu đồ
    tab1, tab2, tab3 = st.tabs(["🎯 Accuracy", "📉 Loss (Log Loss)", "⚖️ F1 Score"])

    # Thiết lập màu sắc: Highlight Logistic Regression (MAIN MODEL)
    colors = ['#FF4B4B' if m == 'Logistic Regression' else '#1f77b4' for m in df['Model']]

    # ── Shared layout config ──
    common_layout = dict(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", size=13),
        title_font=dict(size=16, color="#1e293b"),
        hoverlabel=dict(bgcolor="white", font_size=13),
        margin=dict(t=60, b=40, l=50, r=30),
        bargap=0.3,
    )

    # ────────────────────────────────────────────────
    # TAB 1: Accuracy
    # ────────────────────────────────────────────────
    with tab1:
        # Zoom y-axis để thấy sự khác biệt rõ hơn
        y_min_acc = max(0, df['Accuracy'].min() - 0.05)

        fig_acc = go.Figure(data=[go.Bar(
            x=df['Model'], y=df['Accuracy'], marker_color=colors,
            text=[f"{v:.4f}" for v in df['Accuracy']],
            textposition='outside',
            textfont=dict(size=13, color="#1e293b"),
            hovertemplate="<b>%{x}</b><br>Accuracy: %{y:.4f}<extra></extra>",
        )])
        fig_acc.update_layout(
            **common_layout,
            title="Accuracy Comparison (Càng cao càng tốt)",
            yaxis_title="Accuracy Score",
            yaxis=dict(range=[y_min_acc, 1.02]),
        )
        # Đường tham chiếu 95%
        fig_acc.add_hline(y=0.95, line_dash="dot", line_color="#94a3b8", line_width=1,
                          annotation_text="Ngưỡng 95%", annotation_position="top left",
                          annotation_font=dict(size=11, color="#94a3b8"))
        st.plotly_chart(fig_acc, use_container_width=True)

    # ────────────────────────────────────────────────
    # TAB 2: Log Loss
    # ────────────────────────────────────────────────
    with tab2:
        # Xác định xem SVM có sử dụng Platt Scaling không (probability=True trên SVC)
        has_svm = "Linear SVM" in df['Model'].values

        fig_loss = go.Figure(data=[go.Bar(
            x=df['Model'], y=df['Loss'], marker_color=colors,
            text=[f"{v:.4f}" for v in df['Loss']],
            textposition='outside',
            textfont=dict(size=13, color="#1e293b"),
            hovertemplate="<b>%{x}</b><br>Log Loss: %{y:.4f}<extra></extra>",
        )])
        fig_loss.update_layout(
            **common_layout,
            title="Log Loss Comparison (Càng thấp càng tốt)",
            yaxis_title="Log Loss (Cross-Entropy)",
            yaxis=dict(rangemode="tozero"),
        )
        st.plotly_chart(fig_loss, use_container_width=True)

        # Cảnh báo quan trọng về Log Loss của SVM
        if has_svm:
            st.info(
                "⚠️ **Lưu ý về Log Loss của Linear SVM:**\n\n"
                "- `SVC(probability=True)` sử dụng **Platt Scaling** (một bước hiệu chuẩn thêm) để ước lượng xác suất, "
                "thay vì xuất xác suất trực tiếp như Logistic Regression hay Naive Bayes.\n"
                "- Platt Scaling có thể tạo ra xác suất **quá tự tin** (rất gần 0 hoặc 1), "
                "dẫn đến giá trị Log Loss **thấp giả tạo** — không phản ánh chính xác khả năng ước lượng xác suất của mô hình.\n"
                "- Do đó, **không nên so sánh trực tiếp Log Loss giữa SVM và các mô hình khác**. "
                "Hãy ưu tiên dùng **Accuracy** và **F1 Score** để đánh giá SVM."
            )
        st.caption("📝 Loss được đo bằng `log_loss` (Cross-Entropy). Giá trị càng nhỏ cho thấy xác suất dự đoán của mô hình càng chính xác.")

    # ────────────────────────────────────────────────
    # TAB 3: F1 Score
    # ────────────────────────────────────────────────
    with tab3:
        y_min_f1 = max(0, df['F1 Score'].min() - 0.05)

        fig_f1 = go.Figure(data=[go.Bar(
            x=df['Model'], y=df['F1 Score'], marker_color=colors,
            text=[f"{v:.4f}" for v in df['F1 Score']],
            textposition='outside',
            textfont=dict(size=13, color="#1e293b"),
            hovertemplate="<b>%{x}</b><br>F1 Score: %{y:.4f}<extra></extra>",
        )])
        fig_f1.update_layout(
            **common_layout,
            title="F1 Score Comparison (Càng cao càng tốt)",
            yaxis_title="F1 Score",
            yaxis=dict(range=[y_min_f1, 1.02]),
        )
        fig_f1.add_hline(y=0.95, line_dash="dot", line_color="#94a3b8", line_width=1,
                          annotation_text="Ngưỡng 95%", annotation_position="top left",
                          annotation_font=dict(size=11, color="#94a3b8"))
        st.plotly_chart(fig_f1, use_container_width=True)

    # ────────────────────────────────────────────────
    # Bảng tổng hợp
    # ────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📋 Bảng tổng hợp (Metrics Summary Table)")

    # Format số đẹp hơn
    df_display = df.copy()
    df_display['Accuracy'] = df_display['Accuracy'].map(lambda x: f"{x:.4f}")
    df_display['Loss'] = df_display['Loss'].map(lambda x: f"{x:.4f}")
    df_display['F1 Score'] = df_display['F1 Score'].map(lambda x: f"{x:.4f}")

    # Highlight trực quan
    styled_df = df.style.highlight_max(subset=['Accuracy', 'F1 Score'], color='rgba(40, 167, 69, 0.3)') \
                        .highlight_min(subset=['Loss'], color='rgba(251, 191, 36, 0.3)') \
                        .format({'Accuracy': '{:.4f}', 'Loss': '{:.4f}', 'F1 Score': '{:.4f}'})

    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # ── Tóm tắt mô hình tốt nhất ──
    st.markdown("---")
    st.subheader("🏆 Tóm tắt")
    best_acc_model = df.loc[df['Accuracy'].idxmax(), 'Model']
    best_f1_model = df.loc[df['F1 Score'].idxmax(), 'Model']
    best_loss_model = df.loc[df['Loss'].idxmin(), 'Model']

    c1, c2, c3 = st.columns(3)
    c1.metric("🎯 Best Accuracy", best_acc_model, f"{df['Accuracy'].max():.4f}")
    c2.metric("⚖️ Best F1 Score", best_f1_model, f"{df['F1 Score'].max():.4f}")
    c3.metric("📉 Lowest Loss*", best_loss_model, f"{df['Loss'].min():.4f}")

    if best_loss_model == "Linear SVM":
        st.caption("\\* Log Loss của Linear SVM dùng Platt Scaling — tham khảo Accuracy/F1 để đánh giá chính xác hơn.")