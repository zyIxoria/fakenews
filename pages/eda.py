from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from pages._ui import (
    get_dataframe,
    get_figures_mapping,
    get_text_column,
    render_section_title,
)


def _safe_value_counts(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    counts = frame[column].astype(str).value_counts().reset_index()
    counts.columns = [column, "Count"]
    return counts


def render(state: Any) -> None:
    """Render the dataset exploration and EDA page."""
    frame = get_dataframe(state)
    figures = get_figures_mapping(state)

    render_section_title(
        "Dataset & EDA",
        "Inspect the raw data, class balance, subject distributions, and exploratory charts that inform the model pipeline.",
    )

    if frame is None or frame.empty:
        st.warning("No dataset is available in the pipeline state yet.")
        return

    text_column = get_text_column(frame)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Rows", f"{frame.shape[0]:,}")
    with c2:
        st.metric("Columns", f"{frame.shape[1]:,}")
    with c3:
        st.metric("Missing Values", f"{int(frame.isna().sum().sum()):,}")
    with c4:
        st.metric("Text Column", text_column or "text")

    tab_preview, tab_distribution, tab_text, tab_visuals = st.tabs(
        ["Preview", "Distribution", "Text Analysis", "Visuals"]
    )

    with tab_preview:
        st.subheader("Dataset preview")
        st.dataframe(frame.head(20), use_container_width=True, hide_index=True)

        st.subheader("Column overview")
        overview = pd.DataFrame(
            {
                "Column": frame.columns,
                "Non-Null": [int(frame[col].notna().sum()) for col in frame.columns],
                "Unique": [int(frame[col].nunique(dropna=True)) for col in frame.columns],
                "Type": [str(frame[col].dtype) for col in frame.columns],
            }
        )
        st.dataframe(overview, use_container_width=True, hide_index=True)

    with tab_distribution:
        left, right = st.columns(2, gap="large")
        with left:
            if "subject" in frame.columns:
                st.subheader("Subject distribution")
                subject_counts = _safe_value_counts(frame, "subject")
                st.bar_chart(subject_counts.set_index("subject"))
            else:
                st.info("Subject column is not available in the current dataset.")
        with right:
            label_column = next((col for col in ("label", "target", "class", "category") if col in frame.columns), None)
            if label_column:
                st.subheader("Label balance")
                label_counts = _safe_value_counts(frame, label_column)
                st.bar_chart(label_counts.set_index(label_column))
            else:
                st.info("A label column is not available on the loaded dataframe. The pipeline may expose labels elsewhere.")

        if "date" in frame.columns:
            st.subheader("Date samples")
            st.write(frame["date"].astype(str).head(20))

    with tab_text:
        if text_column:
            st.subheader("Text length exploration")
            lengths = frame[text_column].fillna("").astype(str).str.len()
            hist_df = pd.DataFrame({"Text Length": lengths})
            st.line_chart(hist_df.head(200))
            st.caption("The chart above shows the first 200 text lengths for a quick distribution preview.")
        else:
            st.info("No text column could be inferred for text-length analysis.")

        st.subheader("Word cloud")
        wordcloud_figure = figures.get("wordcloud") or figures.get("word_cloud")
        if wordcloud_figure is not None:
            st.pyplot(wordcloud_figure)
        else:
            st.info("A precomputed word cloud will appear here when provided by the pipeline state.")

    with tab_visuals:
        st.subheader("Available figures")
        if not figures:
            st.info("No exploratory figures were provided in the state.")
        else:
            for name, figure in figures.items():
                if name in {"wordcloud", "word_cloud"}:
                    continue
                st.markdown(f"**{name.replace('_', ' ').title()}**")
                if hasattr(figure, "__class__"):
                    try:
                        st.pyplot(figure)
                    except Exception:
                        st.write(figure)
                else:
                    st.write(figure)