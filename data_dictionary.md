# Data Dictionary and Definitions

## Dataset 1: Fake News Dataset (`fake_news.csv`)

**Overview:** Binary classification dataset containing news articles labeled as real or fake. Each row represents a single article with its headline, body text, topic category, and publication date. The dataset contains 2,500 rows and 5 columns. Class distribution is near-balanced: 1,307 real articles (52.3%) and 1,193 fake articles (47.7%). One missing value exists in the `date` column; all other columns are complete. The `text` column is the primary input to the NLP pipeline — it is preprocessed, vectorized via TF-IDF, and combined with a TextBlob sentiment score before model training.

---

### Source Columns

**title**

- Data Type: String
- Description: The headline of the news article as it appeared at publication.
- Calculations: None; used for reference and optional feature engineering. Not fed into the primary TF-IDF pipeline, only `text` is used.
- Usage Notes: May contain punctuation, special characters, and mixed case. Some titles in fake news articles use exaggerated capitalization or sensational phrasing as a stylistic signal, though this is not exploited directly in the current pipeline. No missing values.
- Allowed Values: Non-empty strings.

---

**text**

- Data Type: String
- Description: The full body text of the news article.
- Calculations: Preprocessed in `preprocess_text()`: lowercased, non-alphabetic characters removed, tokenized, stopwords removed (including a custom set of news-source tokens such as "reuters" and "ap"), and lemmatized. The cleaned result is stored in a new `cleaned_text` column. A TextBlob sentiment polarity score is then computed from `cleaned_text` and stored separately.
- Usage Notes: Primary feature input to the TF-IDF vectorizer. Text length varies widely across articles; word count distributions differ between real and fake classes (visible in EDA). Removing news-source tokens prevents the model from using publisher identity as a proxy for the label. No missing values.
- Allowed Values: Non-empty strings.

---

**subject**

- Data Type: String (nominal categorical)
- Description: The topic category of the article as assigned by the original dataset curators.
- Calculations: None; not used as a model feature in the current pipeline. Used only in EDA via `plot_subject_distribution()` to examine whether fake news concentrates in specific topic areas.
- Usage Notes: Categories include values such as "politics", "News", "left-news", "Government News", "US_News", and "Middle-east". The distribution of categories differs between real and fake articles, which reflects the sources the dataset was drawn from rather than a representative sample of all news topics. No missing values.
- Allowed Values: Non-empty category strings.

---

**date**

- Data Type: String (date-formatted)
- Description: The publication date of the article, stored as a string rather than a parsed datetime.
- Calculations: None; not used as a model feature in the current pipeline.
- Usage Notes: One missing value in the dataset. Dates are not standardized to a single format across all rows. If temporal features are added in future work, this column would require parsing and normalization before use.
- Allowed Values: Date strings. One null value is present and should be handled if this column is used.

---

**label** *(Target Variable)*

- Data Type: Integer
- Description: Binary label indicating whether the article is real or fake.
- Calculations: None; this is the prediction target.
- Usage Notes: Class distribution: 0 (real) = 1,307 rows (52.3%), 1 (fake) = 1,193 rows (47.7%). Near-balanced classes; stratified splitting is used but SMOTE oversampling is not required for this dataset. The label convention (0 = real, 1 = fake) is the project standard and matches across both datasets after the WELFake label flip is applied.
- Allowed Values: 0 (real news), 1 (fake news).

---

### Column Relationships

**Text content and label — `text`, `label`:** The body text is the primary signal the model uses to distinguish real from fake articles. EDA shows that fake and real articles differ in average word count, vocabulary, and sentiment distribution, though these differences are not perfectly separable. The preprocessing step strips stopwords and lemmatizes to reduce noise before vectorization, but meaningful signal remains in the remaining vocabulary as reflected in TF-IDF feature importances and SHAP values.

**Headline and body — `title`, `text`:** Titles and body text are correlated by subject matter but differ in length and tone. Some fake articles have sensational or misleading headlines relative to their body content, a pattern that is not captured by the current pipeline since only `text` is fed into TF-IDF. Combining title and body text as a single input is a natural extension.

**Topic and label — `subject`, `label`:** Subject category is correlated with label in this dataset because real and fake articles were drawn from different source pools that tend to cover different topics. This makes `subject` a potentially leaky feature — including it as a model input could inflate performance estimates without generalizing to unseen sources. It is therefore excluded from the pipeline and used only for EDA.

**Date and label — `date`, `label`:** Not examined in the current pipeline. Temporal patterns may exist (e.g., spikes in fake news around political events), but the near-complete absence of temporal feature engineering keeps this relationship unexplored.

---

### Limitations and Caveats

**Source composition bias.** Real and fake articles in this dataset were collected from different websites. Real articles come predominantly from Reuters; fake articles come from a variety of politically partisan or unreliable sources. This means the model may be learning source-specific vocabulary and writing style rather than universal signals of fabrication. The news-source token removal step (`NEWS_SOURCE_TOKENS`) partially mitigates this for known agency names, but structural differences between professional journalism and partisan writing remain.

**Reduced dataset size.** At 2,500 rows this is a relatively small dataset for NLP. The vocabulary coverage of TF-IDF at `max_features=5000` is constrained by the corpus size, and some rare but meaningful terms may not appear frequently enough to be selected as features.

**`subject` column is not source-neutral.** The topic categories reflect the original dataset's collection methodology, not a standardized taxonomy. They should not be interpreted as a clean topical signal applicable to real-world news classification.

**`date` has one missing value and inconsistent formatting.** If date-based features are added in future iterations, this column requires cleaning before use.

**Near-balanced classes mask local imbalance.** The overall 52/48 split is near-balanced, but class balance within specific `subject` categories varies substantially. Models evaluated only on overall metrics may perform unevenly across topic areas.

---
---

## Dataset 2: WELFake Dataset (`WELFake_Dataset.csv`)

**Overview:** Large-scale binary classification dataset aggregated from four public fake news datasets: Kaggle, McIntire, Reuters, and BuzzFeed Political. Each row represents a news article with a headline, body text, and a binary label. The full dataset contains 72,134 rows and 4 columns. **Important:** The original label encoding is inverted relative to the project convention — in the raw file, 0 = fake (35,028 rows, 48.6%) and 1 = real (37,106 rows, 51.4%). The notebook flips labels to match the project standard (0 = real, 1 = fake) before any processing. For computational feasibility, 35,000 rows are sampled using stratified splitting before the NLP pipeline is applied. Missing values: 558 in `title` (0.77%) and 39 in `text` (0.05%); both are handled during preprocessing.

---

### Source Columns

**Unnamed: 0**

- Data Type: Integer
- Description: A carry-over integer index from the original CSV export. Acts as a unique row identifier corresponding to the row's position in the original merged dataset (range: 0–72133).
- Calculations: None; not used as a model feature.
- Usage Notes: This column is an artifact of the CSV serialization process (a pandas index written to file without being suppressed). It carries no semantic meaning and should be ignored or dropped before pipeline processing. Not missing.
- Allowed Values: Non-negative integers from 0 to 72133.

---

**title**

- Data Type: String
- Description: The headline of the news article.
- Calculations: None; not used as a direct model feature in the current pipeline. Only `text` is fed into TF-IDF.
- Usage Notes: 558 missing values (0.77% of rows). Missing titles are not imputed — since `title` is not a pipeline input, missing values in this column do not block processing. Some rows have `NaN` in both `title` and a very short `text`, which may indicate low-quality or placeholder entries in the source datasets.
- Allowed Values: Non-empty strings. Null values present.

---

**text**

- Data Type: String
- Description: The full body text of the news article.
- Calculations: Same preprocessing pipeline as `fake_news.csv`: lowercased, non-alphabetic characters removed, tokenized, stopwords and news-source tokens removed, and lemmatized. Cleaned result stored in `cleaned_text`. Sentiment polarity computed from `cleaned_text` and stored in `sentiment`.
- Usage Notes: 39 missing values (0.05% of rows). Rows with missing `text` should be dropped or imputed before preprocessing, as `preprocess_text()` will coerce `NaN` to the string `"nan"` via `str(text)` — these rows produce zero-length token sequences after preprocessing and contribute no signal to the TF-IDF matrix. Text lengths vary substantially across the four source datasets; this heterogeneity is visible in EDA word-count distributions.
- Allowed Values: Non-empty strings. Null values present.

---

**label** *(Target Variable — requires inversion before use)*

- Data Type: Integer
- Description: Binary label indicating whether the article is real or fake. **The raw encoding is inverted relative to the project convention.**
- Calculations: Labels are flipped at the top of `welfake_analysis.ipynb` before any pipeline steps: `df["label"] = df["label"].map({0: 1, 1: 0})`. After the flip, the column follows the project standard (0 = real, 1 = fake).
- Usage Notes: Raw distribution before flip: 0 (fake) = 35,028 rows (48.6%), 1 (real) = 37,106 rows (51.4%). After flip: 0 (real) = 37,106 rows (51.4%), 1 (fake) = 35,028 rows (48.6%). Near balanced in both directions. The label flip is documented in a markdown cell at the top of the notebook explaining why the inversion is necessary. Stratified sampling (`train_size=35000`) preserves this near-balanced distribution in the working sample.
- Allowed Values (raw file): 0 (fake — original encoding), 1 (real — original encoding). After flip: 0 (real), 1 (fake).

---

### Column Relationships

**Text content and label — `text`, `label`:** As with the primary dataset, the body text is the primary predictive signal. Because WELFake merges four different source datasets, the vocabulary and writing-style differences between real and fake articles may partially reflect source-level differences rather than universal fabrication signals. SHAP analysis on the WELFake model can reveal whether similar terms drive predictions as in the primary dataset, or whether the model is learning dataset-of-origin artifacts.

**Title and text — `title`, `text`:** Both contain article content, but only `text` is used in the pipeline. The 558 rows with missing titles are not affected because `title` is not a pipeline input. Rows with both missing `title` and very short `text` may represent low-quality merged entries from the original aggregation.

**Serial number and label — `Unnamed: 0`, `label`:** The serial number reflects the original row ordering in the merged dataset. If the source datasets were concatenated in a non-random order, serial number could be spuriously correlated with label (e.g., all real articles in one block, all fake in another). This column must not be used as a feature.

---

### Limitations and Caveats

**Multi-source aggregation introduces domain shift.** WELFake merges four datasets collected under different methodologies, time periods, and topic focuses. The merged dataset is not a single coherent corpus, it is a union of heterogeneous collections. A model that performs well on this dataset may be partially exploiting between-dataset differences (e.g., vocabulary differences between Reuters articles and Kaggle fake news) rather than learning a generalizable notion of fake news.

**Inverted label convention.** The raw label encoding (0 = fake, 1 = real) is the opposite of the project standard. Failing to apply the flip before processing will train a classifier with inverted predictions, it will learn to identify real news as the positive class. The flip must be applied before any split or preprocessing step.

**Large dataset size requires sampling.** At 72,134 rows, row-by-row lemmatization in `preprocess_text()` is computationally slow. The notebook samples 35,000 rows using stratified `train_test_split` to preserve class balance while making preprocessing tractable. Results reflect this sample and may differ slightly from a full-dataset run.

**Missing values in `title` and `text`.** 558 rows are missing a title and 39 are missing body text. Missing titles are harmless since `title` is not a pipeline input. Missing body text produces degenerate preprocessed strings (`"nan"` coerced to empty tokens) that contribute zero-length feature vectors to TF-IDF, these rows should be dropped before pipeline execution.

**No `subject` column.** Unlike the primary dataset, WELFake does not include a topic category column. The `plot_subject_distribution()` function handles this gracefully by checking for the column's existence and printing a skip message if absent.

**Near-balanced classes at the aggregate level may hide per-source imbalance.** The overall 51/49 split is near-balanced, but the four source datasets may individually have different class ratios. If one source contributed disproportionately many fake articles and another contributed mostly real articles, the balance is coincidental rather than by design.
