import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.figure_factory as ff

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
            "F1 Score": mets.get("f1_score", 0),
            "Precision": mets.get("precision", 0),
            "Recall": mets.get("recall", 0)
        })
    df = pd.DataFrame(data)

    st.subheader("📊 Visualizing Performance Metrics")
    st.markdown("Mô hình chính (**Logistic Regression**) được làm nổi bật màu **Đỏ** để dễ dàng so sánh.")

    # Tạo Tabs cho 7 biểu đồ
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["🎯 Accuracy", "📉 Loss", "⚖️ F1 Score", "🎯 Precision", "🔄 Recall", "🔲 Confusion Matrix", "📊 So sánh tổng hợp"])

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
    # TAB 4: Precision
    # ────────────────────────────────────────────────
    with tab4:
        y_min_prec = max(0, df['Precision'].min() - 0.05)
        fig_prec = go.Figure(data=[go.Bar(
            x=df['Model'], y=df['Precision'], marker_color=colors,
            text=[f"{v:.4f}" for v in df['Precision']],
            textposition='outside',
            textfont=dict(size=13, color="#1e293b"),
            hovertemplate="<b>%{x}</b><br>Precision: %{y:.4f}<extra></extra>",
        )])
        fig_prec.update_layout(
            **common_layout,
            title="Precision Comparison (Càng cao càng tốt)",
            yaxis_title="Precision",
            yaxis=dict(range=[y_min_prec, 1.02]),
        )
        fig_prec.add_hline(y=0.95, line_dash="dot", line_color="#94a3b8", line_width=1,
                          annotation_text="Ngưỡng 95%", annotation_position="top left",
                          annotation_font=dict(size=11, color="#94a3b8"))
        st.plotly_chart(fig_prec, use_container_width=True)

    # ────────────────────────────────────────────────
    # TAB 5: Recall
    # ────────────────────────────────────────────────
    with tab5:
        y_min_rec = max(0, df['Recall'].min() - 0.05)
        fig_rec = go.Figure(data=[go.Bar(
            x=df['Model'], y=df['Recall'], marker_color=colors,
            text=[f"{v:.4f}" for v in df['Recall']],
            textposition='outside',
            textfont=dict(size=13, color="#1e293b"),
            hovertemplate="<b>%{x}</b><br>Recall: %{y:.4f}<extra></extra>",
        )])
        fig_rec.update_layout(
            **common_layout,
            title="Recall Comparison (Càng cao càng tốt)",
            yaxis_title="Recall",
            yaxis=dict(range=[y_min_rec, 1.02]),
        )
        fig_rec.add_hline(y=0.95, line_dash="dot", line_color="#94a3b8", line_width=1,
                          annotation_text="Ngưỡng 95%", annotation_position="top left",
                          annotation_font=dict(size=11, color="#94a3b8"))
        st.plotly_chart(fig_rec, use_container_width=True)

    # ────────────────────────────────────────────────
    # TAB 6: Confusion Matrix
    # ────────────────────────────────────────────────
    with tab6:
        st.markdown("Ma trận nhầm lẫn (Confusion Matrix) giúp trực quan hóa số lượng dự đoán **đúng/sai** của từng mô hình trên tập kiểm thử.")

        # Kiểm tra dữ liệu
        has_cm = any(mets.get("confusion_matrix") for mets in metrics.values())

        if not has_cm:
            st.warning(
                "⚠️ **Chưa có dữ liệu Confusion Matrix.** "
                "Vui lòng quay lại tab **Model Training** và bấm **Start Training Pipeline** lại để tạo dữ liệu."
            )
        else:
            # ── Hướng dẫn đọc ──
            with st.expander("💡 Hướng dẫn đọc Confusion Matrix", expanded=False):
                st.markdown("""
                | Ô | Viết tắt | Ý nghĩa | Đánh giá |
                |---|---------|---------|----------|
                | Trên-Trái | **TN** (True Negative) | Dự đoán **Fake** và thực tế là **Fake** | ✅ Đúng |
                | Trên-Phải | **FP** (False Positive) | Dự đoán **Real** nhưng thực tế là **Fake** | ❌ Sai (Loại I) |
                | Dưới-Trái | **FN** (False Negative) | Dự đoán **Fake** nhưng thực tế là **Real** | ❌ Sai (Loại II) |
                | Dưới-Phải | **TP** (True Positive) | Dự đoán **Real** và thực tế là **Real** | ✅ Đúng |

                > 🎯 Mô hình tốt sẽ có **giá trị lớn trên đường chéo chính** (TN, TP) và **giá trị nhỏ ở 2 ô còn lại** (FP, FN).
                """)

            st.markdown("---")

            # ── Hiển thị từng model ──
            model_names = [name for name in metrics if metrics[name].get("confusion_matrix")]
            labels = ["Fake (0)", "Real (1)"]

            for idx, model_name in enumerate(model_names):
                cm = metrics[model_name]["confusion_matrix"]
                tn, fp = cm[0][0], cm[0][1]
                fn, tp = cm[1][0], cm[1][1]
                total = tn + fp + fn + tp
                correct = tn + tp
                wrong = fp + fn
                acc_pct = (correct / total * 100) if total > 0 else 0

                # ── Title ──
                is_main = model_name == "Logistic Regression"
                badge = " ⭐ MAIN" if is_main else ""
                st.markdown(f"### {idx + 1}. {model_name}{badge}")

                # ── Chart + Stats side by side ──
                col_chart, col_stats = st.columns([3, 2], gap="large")

                with col_chart:
                    z = cm
                    z_text = [[str(val) for val in row] for row in z]

                    fig_cm = ff.create_annotated_heatmap(
                        z=z,
                        x=labels,
                        y=labels,
                        annotation_text=z_text,
                        colorscale="Blues",
                        showscale=True,
                    )

                    fig_cm.update_layout(
                        xaxis_title="Predicted Label",
                        yaxis_title="Actual Label",
                        font=dict(family="Inter, sans-serif", size=13),
                        margin=dict(t=20, b=60, l=80, r=40),
                        height=320,
                        template="plotly_white",
                    )
                    fig_cm.update_yaxes(autorange="reversed")

                    # Annotation styling — chữ sáng trên nền tối, chữ tối trên nền sáng
                    all_vals = [val for row in z for val in row]
                    threshold = (max(all_vals) + min(all_vals)) / 2
                    for annotation in fig_cm.layout.annotations:
                        cell_val = int(annotation.text)
                        text_color = "#ffffff" if cell_val > threshold else "#1e293b"
                        annotation.font = dict(size=22, color=text_color, family="Inter, sans-serif")

                    st.plotly_chart(fig_cm, use_container_width=True)

                with col_stats:
                    # Metrics cards
                    st.markdown(f"""
                    <div style="
                        background: rgba(40, 167, 69, 0.06);
                        border: 1px solid rgba(40, 167, 69, 0.2);
                        border-radius: 10px;
                        padding: 14px;
                        margin-bottom: 10px;
                    ">
                        <div style="font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em;">✅ Dự đoán đúng</div>
                        <div style="font-size: 1.5rem; font-weight: 700; color: #28a745;">{correct} <span style="font-size: 0.85rem; color: #64748b;">/ {total}</span></div>
                        <div style="font-size: 0.85rem; color: #28a745; font-weight: 600;">{acc_pct:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown(f"""
                    <div style="
                        background: rgba(255, 75, 75, 0.06);
                        border: 1px solid rgba(255, 75, 75, 0.2);
                        border-radius: 10px;
                        padding: 14px;
                        margin-bottom: 10px;
                    ">
                        <div style="font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em;">❌ Dự đoán sai</div>
                        <div style="font-size: 1.5rem; font-weight: 700; color: #FF4B4B;">{wrong} <span style="font-size: 0.85rem; color: #64748b;">/ {total}</span></div>
                        <div style="font-size: 0.85rem; color: #FF4B4B; font-weight: 600;">{(wrong / total * 100) if total > 0 else 0:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Chi tiết 4 ô
                    st.markdown(f"""
                    <div style="
                        background: #f8fafc;
                        border: 1px solid #e2e8f0;
                        border-radius: 10px;
                        padding: 14px;
                    ">
                        <div style="font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 8px;">Chi tiết</div>
                        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 0.85rem;">
                            <div>🟢 <strong>TN</strong> = {tn}</div>
                            <div>🔴 <strong>FP</strong> = {fp}</div>
                            <div>🔴 <strong>FN</strong> = {fn}</div>
                            <div>🟢 <strong>TP</strong> = {tp}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # ── Giải thích cho từng model ──
                precision_val = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall_val = tp / (tp + fn) if (tp + fn) > 0 else 0

                # Đánh giá tự động
                if wrong == 0:
                    verdict = "🏆 **Hoàn hảo!** Model không mắc bất kỳ lỗi phân loại nào."
                    verdict_color = "#28a745"
                elif acc_pct >= 98:
                    verdict = f"✅ **Rất tốt.** Chỉ sai **{wrong}** trên tổng **{total}** mẫu."
                    verdict_color = "#28a745"
                elif acc_pct >= 95:
                    verdict = f"👍 **Tốt.** Sai **{wrong}** trên **{total}** mẫu ({100 - acc_pct:.1f}% lỗi)."
                    verdict_color = "#3b82f6"
                elif acc_pct >= 90:
                    verdict = f"⚠️ **Khá.** Sai **{wrong}** trên **{total}** mẫu — có thể cải thiện thêm."
                    verdict_color = "#f59e0b"
                else:
                    verdict = f"❌ **Cần cải thiện.** Sai **{wrong}** trên **{total}** mẫu ({100 - acc_pct:.1f}% lỗi)."
                    verdict_color = "#FF4B4B"

                # Chi tiết lỗi
                error_details = []
                if fp > 0:
                    error_details.append(f"- **{fp} tin Fake** bị phân loại nhầm thành Real (False Positive) → Nguy hiểm: người dùng có thể tin vào tin giả.")
                if fn > 0:
                    error_details.append(f"- **{fn} tin Real** bị phân loại nhầm thành Fake (False Negative) → Tin thật bị gắn nhãn sai.")
                if not error_details:
                    error_details.append("- Không có lỗi phân loại nào! 🎉")

                st.markdown(f"""
                <div style="
                    background: #f8fafc;
                    border-left: 4px solid {verdict_color};
                    border-radius: 0 8px 8px 0;
                    padding: 12px 16px;
                    margin: 8px 0 20px 0;
                    font-size: 0.9rem;
                    color: #334155;
                ">
                    <strong>📝 Nhận xét {model_name}:</strong><br/>
                    {verdict}<br/>
                    Precision = {precision_val*100:.1f}% · Recall = {recall_val*100:.1f}%
                </div>
                """, unsafe_allow_html=True)

                with st.expander(f"🔍 Chi tiết lỗi của {model_name}", expanded=False):
                    st.markdown("\n".join(error_details))
                    if fp > 0:
                        st.markdown(f"> 💡 **FP cao** nghĩa là model thiếu cảnh giác — dễ bỏ qua tin giả.")
                    if fn > 0:
                        st.markdown(f"> 💡 **FN cao** nghĩa là model quá nghiêm khắc — dễ gắn nhầm tin thật thành giả.")

                if idx < len(model_names) - 1:
                    st.markdown("---")

    # ────────────────────────────────────────────────
    # TAB 7: So sánh tổng hợp (Grouped Bar)
    # ────────────────────────────────────────────────
    with tab7:
        st.markdown("Biểu đồ grouped bar giúp so sánh trực tiếp các chỉ số của **4 mô hình** trên cùng một khung hình.")

        has_prec_recall_tab7 = df['Precision'].sum() > 0 and df['Recall'].sum() > 0

        # ── Chart 1: Accuracy & F1 Score ──
        st.markdown("#### 📊 Accuracy vs F1 Score")

        model_colors = {
            "Logistic Regression":     "#FF4B4B",
            "Multinomial Naive Bayes": "#FF6B9D",
            "Random Forest":           "#4ECDC4",
            "Linear SVM":              "#F59E0B",
        }
        bar_colors_acc = [model_colors.get(m, "#1f77b4") for m in df["Model"]]

        fig_group1 = go.Figure()

        fig_group1.add_trace(go.Bar(
            name="Accuracy",
            x=df["Model"],
            y=df["Accuracy"],
            marker_color=["#FF4B4B", "#FF6B9D", "#4ECDC4", "#F59E0B"][:len(df)],
            text=[f"{v*100:.2f}%" for v in df["Accuracy"]],
            textposition="outside",
            textfont=dict(size=12, color="#1e293b"),
            hovertemplate="<b>%{x}</b><br>Accuracy: %{y:.4f}<extra></extra>",
        ))

        fig_group1.add_trace(go.Bar(
            name="F1 Score",
            x=df["Model"],
            y=df["F1 Score"],
            marker_color=["rgba(255,75,75,0.5)", "rgba(255,107,157,0.5)", "rgba(78,205,196,0.5)", "rgba(245,158,11,0.5)"][:len(df)],
            text=[f"{v*100:.2f}%" for v in df["F1 Score"]],
            textposition="outside",
            textfont=dict(size=12, color="#1e293b"),
            hovertemplate="<b>%{x}</b><br>F1 Score: %{y:.4f}<extra></extra>",
        ))

        y_min1 = max(0, min(df["Accuracy"].min(), df["F1 Score"].min()) - 0.05)

        fig_group1.update_layout(
            **common_layout,
            barmode="group",
            bargroupgap=0.08,
            title="Accuracy & F1 Score — So sánh 4 Models",
            yaxis_title="Score",
            yaxis=dict(range=[y_min1, 1.06]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_group1.add_hline(y=0.95, line_dash="dot", line_color="#94a3b8", line_width=1,
                             annotation_text="Ngưỡng 95%", annotation_position="top left",
                             annotation_font=dict(size=11, color="#94a3b8"))

        st.plotly_chart(fig_group1, use_container_width=True)

        # ── Chart 2: Precision & Recall (nếu có) ──
        if has_prec_recall_tab7:
            st.markdown("#### 🎯 Precision vs Recall")

            fig_group2 = go.Figure()

            fig_group2.add_trace(go.Bar(
                name="Precision",
                x=df["Model"],
                y=df["Precision"],
                marker_color=["#FF4B4B", "#FF6B9D", "#4ECDC4", "#F59E0B"][:len(df)],
                text=[f"{v*100:.2f}%" for v in df["Precision"]],
                textposition="outside",
                textfont=dict(size=12, color="#1e293b"),
                hovertemplate="<b>%{x}</b><br>Precision: %{y:.4f}<extra></extra>",
            ))

            fig_group2.add_trace(go.Bar(
                name="Recall",
                x=df["Model"],
                y=df["Recall"],
                marker_color=["rgba(255,75,75,0.5)", "rgba(255,107,157,0.5)", "rgba(78,205,196,0.5)", "rgba(245,158,11,0.5)"][:len(df)],
                text=[f"{v*100:.2f}%" for v in df["Recall"]],
                textposition="outside",
                textfont=dict(size=12, color="#1e293b"),
                hovertemplate="<b>%{x}</b><br>Recall: %{y:.4f}<extra></extra>",
            ))

            y_min2 = max(0, min(df["Precision"].min(), df["Recall"].min()) - 0.05)

            fig_group2.update_layout(
                **common_layout,
                barmode="group",
                bargroupgap=0.08,
                title="Precision & Recall — So sánh 4 Models",
                yaxis_title="Score",
                yaxis=dict(range=[y_min2, 1.06]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            fig_group2.add_hline(y=0.95, line_dash="dot", line_color="#94a3b8", line_width=1,
                                 annotation_text="Ngưỡng 95%", annotation_position="top left",
                                 annotation_font=dict(size=11, color="#94a3b8"))

            st.plotly_chart(fig_group2, use_container_width=True)
        else:
            st.info("ℹ️ Train lại model để xem biểu đồ **Precision & Recall**.")

        # ── Bảng xếp hạng tự động ──
        st.markdown("#### 🏅 Xếp hạng nhanh")
        rank_data = []
        for _, row in df.iterrows():
            score_cols = ["Accuracy", "F1 Score"]
            if has_prec_recall_tab7:
                score_cols += ["Precision", "Recall"]
            avg_score = sum(row[c] for c in score_cols) / len(score_cols)
            rank_data.append({
                "Model": row["Model"],
                "Accuracy": f"{row['Accuracy']*100:.2f}%",
                "F1 Score": f"{row['F1 Score']*100:.2f}%",
                "Precision": f"{row['Precision']*100:.2f}%" if has_prec_recall_tab7 else "—",
                "Recall": f"{row['Recall']*100:.2f}%" if has_prec_recall_tab7 else "—",
                "Điểm TB": f"{avg_score*100:.2f}%",
            })
        rank_df = pd.DataFrame(rank_data).sort_values("Điểm TB", ascending=False).reset_index(drop=True)
        rank_df.index = rank_df.index + 1  # Bắt đầu từ 1
        rank_df.insert(0, "Hạng", ["🥇", "🥈", "🥉", "4️⃣"][:len(rank_df)])
        st.dataframe(rank_df, use_container_width=True)

    # ────────────────────────────────────────────────
    # Bảng tổng hợp
    # ────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📋 Bảng tổng hợp (Metrics Summary Table)")

    # Kiểm tra xem precision/recall đã có dữ liệu chưa
    has_prec_recall = df['Precision'].sum() > 0 and df['Recall'].sum() > 0

    if not has_prec_recall:
        st.warning(
            "⚠️ **Precision và Recall đang hiển thị 0.0000** vì model được train trước khi có chỉ số này. "
            "Vui lòng quay lại tab **Model Training** và bấm **Start Training Pipeline** lại để cập nhật đầy đủ các chỉ số."
        )

    # Highlight trực quan
    highlight_cols = ['Accuracy', 'F1 Score']
    if has_prec_recall:
        highlight_cols += ['Precision', 'Recall']

    styled_df = df.style.highlight_max(subset=highlight_cols, color='rgba(40, 167, 69, 0.3)') \
                        .highlight_min(subset=['Loss'], color='rgba(251, 191, 36, 0.3)') \
                        .format({'Accuracy': '{:.4f}', 'Loss': '{:.4f}', 'F1 Score': '{:.4f}', 'Precision': '{:.4f}', 'Recall': '{:.4f}'})

    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # ── Tóm tắt mô hình tốt nhất ──
    st.markdown("---")
    st.subheader("🏆 Tóm tắt")
    best_acc_model = df.loc[df['Accuracy'].idxmax(), 'Model']
    best_f1_model = df.loc[df['F1 Score'].idxmax(), 'Model']
    best_loss_model = df.loc[df['Loss'].idxmin(), 'Model']

    row1_c1, row1_c2, row1_c3 = st.columns(3)
    row1_c1.metric("🎯 Best Accuracy", best_acc_model, f"{df['Accuracy'].max():.4f}")
    row1_c2.metric("⚖️ Best F1 Score", best_f1_model, f"{df['F1 Score'].max():.4f}")
    row1_c3.metric("📉 Lowest Loss*", best_loss_model, f"{df['Loss'].min():.4f}")

    if has_prec_recall:
        best_prec_model = df.loc[df['Precision'].idxmax(), 'Model']
        best_rec_model = df.loc[df['Recall'].idxmax(), 'Model']
        row2_c1, row2_c2 = st.columns(2)
        row2_c1.metric("🎯 Best Precision", best_prec_model, f"{df['Precision'].max():.4f}")
        row2_c2.metric("🔄 Best Recall", best_rec_model, f"{df['Recall'].max():.4f}")

    if best_loss_model == "Linear SVM":
        st.caption("\\* Log Loss của Linear SVM dùng Platt Scaling — tham khảo Accuracy/F1 để đánh giá chính xác hơn.")