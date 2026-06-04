import os
import json
import pandas as pd
import streamlit as st


def render(state: dict) -> None:
    st.title("🧠 Model Training Pipeline")
    st.markdown("Tiến hành trích xuất đặc trưng **TF-IDF** và huấn luyện các mô hình Machine Learning truyền thống.")
    
    if st.button("🚀 Start Training Pipeline", type="primary"):
        # Lazy import — tránh lỗi atexit trên Python 3.14 khi Streamlit hot-reload
        from sklearn.model_selection import train_test_split
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, confusion_matrix
        import joblib

        with st.spinner("Loading dataset..."):
            try:
                fake_df = pd.read_csv("data/Fake.csv")
                true_df = pd.read_csv("data/True.csv")
            except FileNotFoundError:
                st.error("❌ Không tìm thấy Dataset! Vui lòng đặt file Fake.csv và True.csv vào thư mục `data/`.")
                return
            
            # Gán nhãn: Fake = 0, Real = 1
            fake_df["label"] = 0
            true_df["label"] = 1
            df = pd.concat([fake_df, true_df], ignore_index=True)
            df["content"] = df["title"] + " " + df["text"]
            
            # Lấy sample ngẫu nhiên để tránh quá tải Streamlit (xoá dòng này nếu muốn train 100% dữ liệu)
            df = df.sample(n=min(10000, len(df)), random_state=42)
            
        with st.spinner("Extracting TF-IDF Features..."):
            X = df["content"]
            y = df["label"]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')
            X_train_vec = vectorizer.fit_transform(X_train)
            X_test_vec = vectorizer.transform(X_test)
            
            os.makedirs("models", exist_ok=True)
            os.makedirs("results", exist_ok=True)
            joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
            
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Multinomial Naive Bayes": MultinomialNB(),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Linear SVM": SVC(kernel='linear', probability=True, random_state=42) # probability=True để lấy predict_proba
        }
        
        metrics_results = {}
        st.markdown("### Tiến trình huấn luyện")
        progress_bar = st.progress(0)
        
        for i, (name, model) in enumerate(models.items()):
            with st.spinner(f"Đang huấn luyện {name}..."):
                # Huấn luyện
                model.fit(X_train_vec, y_train)
                
                # Đánh giá
                y_pred = model.predict(X_test_vec)
                y_pred_proba = model.predict_proba(X_test_vec)
                
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred)
                rec = recall_score(y_test, y_pred)
                loss = log_loss(y_test, y_pred_proba) # Log Loss cho hàm loss
                cm = confusion_matrix(y_test, y_pred).tolist()  # Lưu dạng list 2D
                
                metrics_results[name] = {"accuracy": acc, "f1_score": f1, "precision": prec, "recall": rec, "loss": loss, "confusion_matrix": cm}
                
                # Lưu Models & Metrics
                model_filename = name.lower().replace(" ", "_") + "_model.pkl"
                joblib.dump(model, f"models/{model_filename}")
                
                with open(f"results/{name.lower().replace(' ', '_')}_metrics.json", "w") as f:
                    json.dump(metrics_results[name], f)
                    
            progress_bar.progress((i + 1) / len(models))
            
        # Update state tạm thời để hiển thị ngay lập tức
        state["metrics"] = metrics_results
        
        df_results = pd.DataFrame.from_dict(metrics_results, orient='index')
        df_results.to_csv("results/model_comparison.csv")
        
        st.success("✅ Training hoàn tất! Trọng số các mô hình đã được lưu lại.")
        st.info("Chuyển sang trang **Evaluation** để xem 3 biểu đồ so sánh chi tiết.")