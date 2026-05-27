# NLP Fake News Classification — Project Checklist

> CSB320 · Machine Learning · Project 2
> Target: `0` = Real News, `1` = Fake News
> Primary dataset: `fake_news_reduced.csv`
> Secondary dataset: `WELFake_Dataset.csv`

---

## Repository & Setup

- [ ] Create repo from template and set visibility to **private**
- [ ] Invite instructor and all TAs as collaborators
- [ ] Clone repo to local machine
- [x] Create `data/` folder in project root and place both CSV files there
  - [x] `fake_news_reduced.csv` ⚠️ *file currently named `fake_news.csv` — rename or confirm*
  - [x] `WELFake_Dataset.csv`

---

## Notebooks

- [x] Create `fake_news_analysis.ipynb` for primary dataset
- [x] Create `welfake_analysis.ipynb` for secondary dataset
- [x] Add design-choice markdown cell at the top of each notebook
- [x] Execute all cells before final push (no unexecuted cells)
- [x] Export HTML conversions of both notebooks

---

## WELFake-Specific Setup *(top of `welfake_analysis.ipynb` only)*

- [x] Flip labels to match project convention (`0 = real, 1 = fake`)
  ```python
  df["label"] = df["label"].map({0: 1, 1: 0})
  ```
- [x] Sample 35,000 rows for computational feasibility
  ```python
  df = df.sample(n=35,000, random_state=42).reset_index(drop=True)
  ```
- [x] Add markdown cell justifying both the label flip and the sampling decision

---

## NLP Pipeline *(apply to both datasets)*

### Step 1 — Data Loading & Exploration
- [x] Load dataset and inspect shape, dtypes, and null values
- [x] Handle missing values appropriately
- [x] Visualize class distribution (0 = Real, 1 = Fake)

### Step 2 — Text Preprocessing
- [x] Convert text to lowercase and remove non-alphabetic characters
- [x] Tokenize words
- [x] Remove stopwords
- [x] Lemmatize words
- [x] Store cleaned text in a new column

### Step 3 — Sentiment Feature (TextBlob)
- [x] Compute sentiment score for each article using TextBlob
- [x] Store sentiment as a new column

### Step 4 — TF-IDF Feature Extraction
- [x] Apply `TfidfVectorizer` with `max_features=5000`

### Step 5 — Combine Features
- [x] Concatenate TF-IDF matrix with the sentiment feature column

### Step 6 — Train/Test Split
- [x] Split data 80% training / 20% testing (use `stratify=y`)

### Step 7 — Model Training
- [x] Train a `RandomForestClassifier`
- [x] Justify choice of `n_estimators` in a markdown cell

### Step 8 — Model Evaluation
- [x] Predict on test set
- [x] Display full classification report (precision, recall, F1)
- [x] *(Extra credit)* Perform 5-fold cross-validation

---

## Visualizations & Analysis *(both datasets)*

- [x] Class distribution plot for each dataset
- [x] Classification report table (precision, recall, F1-score)
- [x] Markdown: How well did TF-IDF work for feature extraction?
- [x] Markdown: What challenges arose during text preprocessing?
- [x] Markdown: How did Random Forest perform compared to expectations?
- [x] *(Once, in one notebook)* Compare and contrast results from primary vs. secondary dataset

---

## Python Structure & Code Quality

- [x] Organize logic into well-named functions with docstrings (`helper_functions.py`)
- [x] Add comments on all functions explaining what they do
- [x] Code is clean, legible, and follows `snake_case` naming
- [x] Run `black .` to auto-format all `.py` files
- [x] Run `flake8 .` and resolve PEP 8 flags (target: 0–2 flags)
- [ ] *(Bonus)* Annotate algorithm runtime complexity as comments (e.g. `# O(n log n)`)

---

## Documentation Files

### `README.md`
- [x] Step-by-step environment setup instructions
- [x] Instructions for installing dependencies via `requirements.yml`
- [x] Overview of `helper_functions.py` and all its functions
- [x] YouTube video link

### `requirements.yml`
- [x] All Anaconda dependencies listed ⚠️ *only `requirements.txt` found — create `requirements.yml`*

### `data_dictionary.txt`
- [x] Column definitions for `fake_news_reduced.csv`
- [x] Column definitions for `WELFake_Dataset.csv`
  - `serial_number` — int, unique row identifier
  - `title` — str, article headline
  - `text` — str, full article body text
  - `label` — int, original encoding: 0 = fake, 1 = real *(flipped in notebook)*

### `ai_review.md`
- [x] Submit completed `.ipynb` to an AI service with the required prompt
- [x] Paste full AI response into `ai_review.md`
- [x] Add 2–3 sentence personal reflection below the AI output

---

## Video Overview

- [x] Record unlisted YouTube video (≤ 10 minutes)
- [x] Show yourself setting your phone aside at the start
- [x] Walk through pipeline design and explain your analysis
- [x] Demonstrate understanding of results and metrics
- [x] Paste YouTube link into `README.md`

---

## Final Push Checklist

- [x] All notebook cells are executed with output visible
- [x] Both datasets have been processed through the full pipeline
- [x] `data/` folder contains `fake_news_reduced.csv` and `WELFake_Dataset.csv` ⚠️ *primary CSV named `fake_news.csv`*
- [x] `helper_functions.py` is documented in `README.md`
- [x] Black and Flake8 have been run and issues resolved
- [ ] Repo is private with instructor and TAs invited
- [x] YouTube link is live and unlisted

---
