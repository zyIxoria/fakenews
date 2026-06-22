import os
import json

def load_state() -> dict:
    """
    Hàm này được gọi từ app.py (thông qua load_pipeline_state).
    Nó sẽ kiểm tra xem đã có model nào được train và lưu ở thư mục kết quả chưa.
    """
    state = {
        "metrics": {},
        "best_model": "Logistic Regression",
        "warning": None
    }
    
    results_dir = "results"
    if os.path.exists(results_dir):
        # Đọc các file JSON chứa metrics của các model đã train
        name_map = {
            "logistic_regression": "Logistic Regression",
            "multinomial_naive_bayes": "Multinomial Naive Bayes",
            "random_forest": "Random Forest",
            "linear_svm": "Linear SVM",
            "ensemble_voting": "Ensemble Voting (LR+RF+NB)"
        }
        for filename in os.listdir(results_dir):
            if filename.endswith("_metrics.json"):
                key = filename.replace("_metrics.json", "")
                model_name = name_map.get(key, key.replace("_", " ").title())
                with open(os.path.join(results_dir, filename), "r") as f:
                    state["metrics"][model_name] = json.load(f)
                    
    return state