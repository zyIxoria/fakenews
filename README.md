# Fake News Detection Dashboard

A university-level **Data Mining / Machine Learning** project built with **Python + Streamlit** to classify news articles as **Fake (0)** or **Real (1)** using classic machine learning models and transparent text preprocessing.

## Project Goals

This dashboard is designed for academic presentation and model comparison. It focuses on:
- Data cleaning and text preprocessing
- Exploratory data analysis (EDA)
- Traditional NLP feature extraction with TF-IDF
- Interpretable machine learning classification
- Model comparison with saved evaluation results and artifacts

## Dataset

This project uses the following CSV files:

- `data/Fake.csv`
- `data/True.csv`

### Required columns
The dataset is expected to contain these columns:

- `title`
- `text`
- `subject`
- `date`

### Label mapping
- **Fake** news articles → `0`
- **Real** news articles → `1`

> Place the CSV files in the `data/` directory before running the app or training pipeline.

## Models Used

The project uses exactly these classical machine learning models:

1. **Logistic Regression** — main model highlighted in the dashboard
2. **Multinomial Naive Bayes**
3. **Random Forest**
4. **Linear SVM**

No CNN, LSTM, BERT, Transformer, or other deep learning approaches are used.

## Text Preprocessing

The preprocessing pipeline applies the following steps:

- convert text to lowercase
- remove URLs
- remove punctuation
- remove numbers
- remove special characters
- remove stopwords using **NLTK**
- tokenization

These steps are applied before feature extraction to improve the quality of the text representation.

## Feature Extraction

The project uses **TF-IDF** with the following configuration:

- `max_features=5000`
- `ngram_range=(1, 2)`

This captures both unigrams and bigrams while keeping the feature space manageable for a university-grade machine learning workflow.

## Expected Saved Artifacts

The application and pipeline are designed to save outputs such as:

- trained models in `models/` using **joblib**
- evaluation summaries in `results/`
- metrics exported as `.json`
- prediction or comparison tables exported as `.csv`

These artifacts support reproducibility and presentation-ready reporting.

## Project Structure

```text
.
├── app.py
├── pages/
├── data/
│   ├── Fake.csv
│   └── True.csv
├── models/
├── results/
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1) Create and activate a virtual environment

```bash
python -m venv .venv
```

Activate it:

- **Windows**
  ```bash
  .venv\Scripts\activate
  ```

- **macOS/Linux**
  ```bash
  source .venv/bin/activate
  ```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Download NLTK resources

If the pipeline or app requests NLTK stopwords/tokenizers, download them once:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

### 4) Confirm dataset placement

Ensure the CSV files are present here:

```text
data/Fake.csv
data/True.csv
```

## Run the Streamlit App

After the project files are in place:

```bash
streamlit run app.py
```

The app is designed with:
- sidebar navigation
- cards and dashboard sections
- tabs for organized presentation
- charts for comparison and EDA
- responsive layout for demo/presentation use

## How to Retrain Models from Scratch

If you want to clear the existing trained models and metrics to start fresh:

1. **Delete saved artifacts:**
   Remove the contents of the `models/` and `results/` directories.
   
   *Windows:*
   ```cmd
   Remove-Item -Recurse -Force models, results
   New-Item -ItemType Directory -Path models, results
   ```
   
   *macOS/Linux:*
   ```bash
   rm -rf models/* results/*
   ```

2. **Run the App and Train:**
   Launch the app (`streamlit run app.py`), navigate to the **Model Training** page from the sidebar, and click the **Start Training Pipeline** button. The app will read from `data/Fake.csv` and `data/True.csv`, train all models, and save new artifacts automatically.

## Recommended Presentation Talking Points

For a university demo, emphasize:

- why fake news detection matters
- how preprocessing cleans noisy news text
- why TF-IDF is effective for classical NLP
- the trade-off between interpretability and performance
- why Logistic Regression is chosen as the main model
- how the other models compare in metrics and stability

## Notes

- This project intentionally uses **classical ML** methods for clarity, interpretability, and academic value.
- The dashboard is intended to be easy to run locally and easy to present in class.
- If you retrain the models, save the outputs in `models/` and `results/` to keep the project reproducible.

## License

This repository is intended for academic and educational use.