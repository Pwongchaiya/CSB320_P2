# CSB320 Project 2 — NLP Fake News Classification

An NLP pipeline that classifies news articles as real (`0`) or fake (`1`) using text preprocessing, TextBlob sentiment analysis, TF-IDF feature extraction, and Random Forest classification — applied independently to two datasets.

- **Fake News** (`fake_news_analysis.ipynb`) — Primary dataset. News articles labeled real (`0`) or fake (`1`). Full preprocessing pipeline: stopword removal, lemmatization, news-source token stripping, TF-IDF (5,000 features) + sentiment. Best model: Random Forest (200 trees).

- **WELFake** (`welfake_analysis.ipynb`) — Secondary dataset. 72,134 articles from four sources (Kaggle, McIntire, Reuters, BuzzFeed Political). Sampled to 35,000 rows for computational feasibility. Labels flipped from original convention (0=fake → 0=real) to match project standard. Same pipeline applied independently.

## YouTube Demo

> **TODO:** Replace this placeholder with your unlisted YouTube link before your final push.

[YouTube Walkthrough](https://www.youtube.com/watch?v=uVeo2bWm_LA)

---

## Environment Setup

### Prerequisites

- [Anaconda](https://www.anaconda.com/download) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) installed

### Step 1 — Clone

```bash
git clone <your-repo-url>
cd <your-repo-name>
```

### Step 2 — Create a virtual environment

```bash
python -m venv .venv
```

### Step 3 — Activate the environment

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### Step 4 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5 — Download required NLP data assets

Run once after activating the environment. Downloads the NLTK corpora and TextBlob assets used by the preprocessing and sentiment functions.

```bash
python -m textblob.download_corpora
```

### Step 6 — Launch Jupyter

```bash
jupyter notebook
```

Open `fake_news_analysis.ipynb` for the primary dataset and `welfake_analysis.ipynb` for the secondary dataset. Run all cells in order from top to bottom.

### Step 7 — Verify installation (optional)

```bash
python -c "import pandas, sklearn, nltk, textblob, shap; print('All packages installed successfully.')"
```

---

## Installing Dependencies

Dependencies are managed via `requirements.txt` (pip):

```
numpy==2.4.4
pandas==3.0.2
matplotlib==3.10.8
seaborn==0.13.2
scikit-learn==1.8.0
scipy==1.17.1
nltk==3.9.4
textblob==0.20.0
imbalanced-learn==0.14.1
shap==0.51.0
wordcloud==1.9.6
jupyter==1.1.1
ipykernel
```

**Install with pip:**

```bash
pip install -r requirements.txt
```

---

## NLP Pipeline

Both notebooks follow the same eight-step pipeline, implemented through `helper_functions.py`:

| Step | Stage | Function |
|---|---|---|
| 1 | Data loading and exploration | `load_and_inspect`, `plot_class_distribution` |
| 2 | Text preprocessing | `add_cleaned_text_column` |
| 3 | Sentiment feature extraction | `add_sentiment_column` |
| 4 | TF-IDF feature extraction | `build_tfidf_features` |
| 5 | Feature combination | `combine_features` |
| 6 | Train/test split | `split_data` |
| 7 | Model training | `train_random_forest` |
| 8 | Model evaluation | `evaluate_model`, `cross_validate_model` |

---

## Helper Functions (`helper_functions.py`)

All pipeline logic is organized into well-documented functions grouped by stage. Import them at the top of each notebook:

```python
from helper_functions import (
    load_and_inspect,
    plot_class_distribution,
    add_cleaned_text_column,
    add_sentiment_column,
    split_data,
    build_tfidf_features,
    combine_features,
    train_random_forest,
    evaluate_model,
    cross_validate_model,
)
```

### Data Loading & Exploration

| Function | Description |
|---|---|
| `load_and_inspect(filepath)` | Loads a CSV and prints shape, column dtypes, and missing value counts. Returns the loaded DataFrame. |
| `plot_class_distribution(df, target_col, negative_label, positive_label)` | Seaborn count plot of the binary target column with configurable class labels. |

### EDA Visualizations

| Function | Description |
|---|---|
| `plot_text_length_distribution(df, text_col, target_col, ...)` | Histogram of article word counts by class, clipped at the 99th percentile to suppress extreme outlier compression. Applied to raw text before preprocessing. |
| `plot_text_length_boxplot(df, text_col, target_col, ...)` | Side-by-side box plot comparing word count distributions for real vs. fake articles. Outliers hidden for readability. |
| `plot_text_length_hist_box(df, text_col, target_col, ...)` | Combined histogram and box plot of article word counts by class, plus per-class descriptive statistics. |
| `plot_top_words(df, text_col, target_col, ..., top_n)` | Horizontal bar charts showing the top N most frequent words per class on raw text. Illustrates why stopword removal is necessary. |
| `plot_wordcloud(df, text_col, target_col, ...)` | Side-by-side word clouds for real and fake articles using raw text. Word size reflects relative frequency within each class. |
| `plot_subject_distribution(df, subject_col, target_col, ...)` | Stacked bar chart of real vs. fake article counts per subject category. Only applicable to datasets with a subject column. |
| `plot_sentiment_distribution(df, text_col, target_col, title)` | TextBlob polarity histogram by class on raw text, plus per-class descriptive statistics. |

### Text Preprocessing

| Function | Description |
|---|---|
| `preprocess_text(text)` | Cleans a single string: lowercase conversion, non-alphabetic character removal, tokenization, stopword removal (including news-source tokens such as "reuters", "ap"), and lemmatization. Applied row-by-row internally. |
| `add_cleaned_text_column(df, text_col, cleaned_col)` | Applies the full preprocessing pipeline to a DataFrame column and stores the result in a new column. Returns a copy of the DataFrame. |

### Sentiment Feature

| Function | Description |
|---|---|
| `compute_sentiment(text)` | Returns a TextBlob polarity score between -1.0 (negative) and 1.0 (positive) for a single string. Applied row-by-row internally. |
| `add_sentiment_column(df, text_col, sentiment_col)` | Computes and stores a sentiment polarity score for each row. Defaults to running on the cleaned text column. Returns a copy of the DataFrame. |

### Feature Extraction

| Function | Description |
|---|---|
| `build_tfidf_features(X_train_text, X_test_text, max_features)` | Fits a `TfidfVectorizer` (max 5,000 features) on training text only and transforms both splits. Returns two sparse matrices and the fitted vectorizer. |
| `combine_features(tfidf_matrix, sentiment_series)` | Horizontally concatenates the TF-IDF sparse matrix with the sentiment column, preserving sparse format for memory efficiency. Returns a combined sparse matrix of shape `(n_samples, 5001)`. |

### Train / Test Split

| Function | Description |
|---|---|
| `split_data(df, text_col, sentiment_col, target_col, test_size, random_state)` | Splits the DataFrame 80/20 with stratified sampling to preserve class distribution. Returns six objects: training and test splits for text, sentiment, and labels. |

### Modeling

| Function | Description |
|---|---|
| `train_random_forest(X_train, y_train, n_estimators, random_state)` | Trains a `RandomForestClassifier` with `n_estimators=200` by default. This value balances predictive stability against runtime — forests below ~100 trees show higher variance, while gains beyond 300 are marginal for text classification at this scale. Uses `n_jobs=-1` for parallel training. Returns the fitted model. |

### Evaluation

| Function | Description |
|---|---|
| `evaluate_model(model, X_test, y_test, negative_label, positive_label)` | Prints a full classification report (precision, recall, F1 per class) and displays a labeled confusion matrix. Returns the predicted label array. |
| `cross_validate_model(model, X_train, y_train, n_splits, random_state)` | Runs 5-fold stratified cross-validation scored on F1. Prints per-fold scores, mean, and standard deviation. Returns the array of fold scores. |

### Feature Importance & Model Explainability

| Function | Description |
|---|---|
| `plot_feature_importances(model, vectorizer, top_n, dataset_label)` | Horizontal bar chart of the top N Random Forest feature importances (mean decrease in impurity). Feature names are drawn from the TF-IDF vocabulary plus a trailing `sentiment` column. |
| `plot_shap_summary(model, X_test, vectorizer, max_display, positive_label)` | SHAP summary plot using `TreeExplainer` showing which TF-IDF words and the sentiment score most influence predictions toward fake or real. Converts sparse matrix to dense internally — avoid calling on the full WELFake set without sampling. |

### Tree Visualization

| Function | Description |
|---|---|
| `plot_rf_tree(model, vectorizer, tree_index, max_depth, ...)` | Renders a single tree from the fitted Random Forest up to `max_depth` levels (default 3). Full trees in a 200-estimator forest are illegible; truncation shows the most important early splits. |

---

## Example Notebook Workflow

```python
from helper_functions import *

# Step 1 — Load and explore
df = load_and_inspect("data/fake_news_reduced.csv")
plot_class_distribution(df)

# Step 2 — Preprocess text
df = add_cleaned_text_column(df)

# Step 3 — Add sentiment feature
df = add_sentiment_column(df)

# Step 6 — Split before TF-IDF to prevent data leakage
X_train_text, X_test_text, X_train_sent, X_test_sent, y_train, y_test = split_data(df)

# Step 4 — TF-IDF feature extraction
X_train_tfidf, X_test_tfidf, vectorizer = build_tfidf_features(X_train_text, X_test_text)

# Step 5 — Combine TF-IDF with sentiment
X_train = combine_features(X_train_tfidf, X_train_sent)
X_test  = combine_features(X_test_tfidf,  X_test_sent)

# Step 7 — Train
model = train_random_forest(X_train, y_train)

# Step 8 — Evaluate
evaluate_model(model, X_test, y_test)
cross_validate_model(model, X_train, y_train)  # extra credit
```

### WELFake-specific setup

WELFake requires two extra steps at the top of `welfake_analysis.ipynb` before the standard pipeline begins.

```python
# WELFake labels are inverted relative to the project target convention
# (0 = fake, 1 = real) so we flip them to match (0 = real, 1 = fake)
df["label"] = df["label"].map({0: 1, 1: 0})

# Sample 35,000 rows for computational feasibility — row-by-row lemmatization
# on the full 72,134-row dataset would be impractically slow
df, _ = train_test_split(df, train_size=35000, random_state=42, stratify=df["label"])
df = df.reset_index(drop=True)
```

---

## Datasets

Both CSV files must be placed inside the `data/` directory before running either notebook.

| File | Description |
|---|---|
| `fake_news_reduced.csv` | Primary dataset — news articles labeled real (`0`) or fake (`1`) |
| `WELFake_Dataset.csv` | Secondary dataset — 72,134 articles merged from four sources (Kaggle, McIntire, Reuters, BuzzFeed Political), labeled fake (`0`) or real (`1`). Labels are flipped in the notebook to match project convention. **Not included in this repo** (233 MB exceeds GitHub's 100 MB limit) — download from [Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) and place in `data/`. |

See `data_dictionary.txt` for full column definitions, data types, and known limitations for each dataset.

---

## Dependencies

All dependencies are managed through `requirements.txt`. Key libraries:

| Package | Version | Purpose |
|---|---|---|
| `python` | 3.11 | Runtime |
| `numpy` | 2.4.4 | Numerical operations |
| `pandas` | 3.0.2 | Data manipulation |
| `scikit-learn` | 1.8.0 | TF-IDF, Random Forest, evaluation |
| `scipy` | 1.17.1 | Sparse matrix operations |
| `nltk` | 3.9.4 | Tokenization, stopword removal, lemmatization |
| `textblob` | 0.20.0 | Sentiment polarity scoring |
| `shap` | 0.51.0 | Tree-based model explainability (SHAP values) |
| `wordcloud` | 1.9.6 | Word cloud visualizations |
| `imbalanced-learn` | 0.14.1 | SMOTE (available if needed for class imbalance) |
| `matplotlib` | 3.10.8 | Plotting |
| `seaborn` | 0.13.2 | Statistical visualizations |
| `jupyter` | 1.1.1 | Notebook environment |

---

## Project Files

```
CSB320_P2/
├── README.md
├── checklist.md
├── ai_review.md                          # AI feedback and personal reflection
├── data_dictionary.txt                   # Column definitions for both datasets
├── requirements.txt                      # pip dependencies
├── helper_functions.py                   # Shared NLP pipeline utility functions
├── fake_news_analysis.ipynb              # Primary dataset notebook
├── welfake_analysis.ipynb                # Secondary dataset notebook
└── data/
    ├── fake_news_reduced.csv             # Primary dataset
    └── WELFake_Dataset.csv               # Secondary dataset
```

---

## Rubric Reference

| Criterion | Points |
|---|---|
| Experiment Design | /10 |
| Text Preprocessing & Data Preparation | /15 |
| Model Implementation & Evaluation | /20 |
| Results Visualization & Interpretation | /20 |
| Python Formatting & Structure | /10 |
| Repository Documentation | /5 |
| AI Review | /5 |
| Linting | /5 |
| Video Overview | /10 |
| **Total** | **/100** |
