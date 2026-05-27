# AI Feedback — CSB320 Project 2: Fake News Classification

**Notebooks reviewed:** `fake_news_analysis.ipynb` (primary) · `welfake_analysis.ipynb` (secondary)

---

## Overall Impression

Both notebooks are well-executed. The writing is clear and precise, the pipeline decisions are consistently justified, and the methodological awareness — especially around data leakage and stratified splitting — is notably strong. The comparison section in the WELFake notebook is a particular highlight. The following feedback is intended to surface specific gaps and sharpen the work further.

---

## Strengths

**Pipeline integrity.** The train/test split is performed before TF-IDF vectorisation in both notebooks, with explicit, correct reasoning. This is a common mistake in student work and you avoided it cleanly.

**Custom stopword list.** Removing news agency tokens (`reuters`, `ap`, `afp`) to prevent source-identity leakage shows genuine domain awareness. Most analyses overlook this entirely.

**Justification depth.** Nearly every design decision — why Random Forest, why 200 estimators, why `max_features=5000`, why text only and not title — is explained with a rationale rather than presented as a default choice.

**Label flip handling in WELFake.** Catching the inverted label convention and correcting it as the very first cleaning operation (before splitting or vectorisation) is exactly correct. Applying the flip at any later stage would have silently corrupted the pipeline.

**Honest limitations sections.** Both notebooks openly acknowledge where the model's discriminative signal may come from metadata artefacts rather than genuine linguistic content. This kind of critical self-evaluation strengthens the analysis considerably.

---

## Issues and Suggestions

### 1. Incomplete sentence in `welfake_analysis.ipynb` — Text Length Distribution

The commentary cell for the text length distribution contains an unfinished sentence:

> "Very short articles of fewer than 50 words, visible as the dense concentration of low word-count values at the left of the histogram."

This sentence has no predicate — it starts a thought and does not complete it. Add a verb and a conclusion (e.g., "…are present in both classes and likely reflect short social-media-style posts included in some of WELFake's constituent datasets.").

### 2. Empty cleaned-text rows are noted but not acted on

Both notebooks report rows that produce empty strings after preprocessing and then leave them in the pipeline. You note correctly that they contribute all-zero TF-IDF rows and do not introduce noise — but you should also state what the consequence is: these rows will always be classified by the Random Forest using only the sentiment score, making them effectively noise from the model's perspective. Consider either dropping them explicitly and documenting the reduction in effective sample size, or at minimum quantifying what proportion of the training set they represent .

### 3. No baseline comparison

Both notebooks train a Random Forest and report 92–97% accuracy, but there is no comparison against a simpler model. A logistic regression or Multinomial Naive Bayes on the same TF-IDF features would take ten lines of code and would immediately show whether the ensemble is actually providing lift over a linear baseline. On text classification tasks like this, logistic regression frequently matches or approaches Random Forest performance, which would be a meaningful finding worth discussing.

### 4. Sentiment computed on cleaned text, not raw text

Sentiment is computed from `cleaned_text` — the text after stopword removal and lemmatisation. TextBlob's lexicon-based sentiment scoring depends on recognising affective words in context. Removing stopwords changes the grammatical structure of sentences in ways that can affect polarity calculation. You acknowledge TextBlob's limitations in the limitations sections, but the more upstream issue — that computing sentiment after aggressive cleaning may degrade the signal further — is not mentioned. This is worth a sentence.

### 5. Primary dataset model evaluation results not shown in prose

The WELFake evaluation cell is followed by detailed prose that includes specific confusion matrix numbers. The primary dataset evaluation cell has no equivalent prose — it ends with the function call and no interpretation. The sections are labelled identically but the primary dataset section is missing its analysis. Add a comparable breakdown of the classification report and confusion matrix for the primary dataset.

### 6. Cross-validation uses a fresh model but on an already-fit feature matrix

In both notebooks, cross-validation is applied on `X_train` — the already-vectorised training matrix. This means the CV folds do not re-fit the TF-IDF vectoriser on each fold's training data; they share the IDF weights computed from the full training split. This is a subtle but real form of leakage within cross-validation: the IDF weights seen in each CV validation fold influenced the vectoriser that transformed that fold. The correct procedure would be to wrap the vectoriser and classifier in a `Pipeline` and pass the raw training text to `cross_val_score`. For this dataset and this model the practical effect is likely small, but the current setup technically violates the independence of each CV fold and should be acknowledged.

---

## Minor Notes

- The `welfake_analysis.ipynb` abstract is detailed and accurate, but at over 250 words it is longer than most readers will engage with. Consider trimming it to the key decisions: dataset size, label flip, sample size, pipeline summary, and results.
- The repeated phrase "as noted in the preprocessing challenges section" appears in both conclusion sections. Self-references within a single document can usually be removed; the reader has just read those sections.
- `df.describe()` in both EDA sections shows only the label column. This is not wrong, but noting explicitly that only `label` appears in the output because all other columns are string-typed would prevent the reader from wondering if columns were dropped.

---

## Summary

The analysis is methodologically sound and the writing is clear and detailed. The two most important items to address before submission are the incomplete sentence in the WELFake text-length section and the missing evaluation prose for the primary dataset. Adding a baseline model comparison and correcting the cross-validation pipeline would meaningfully strengthen the technical contribution.

---

## Personal Reflection

The AI feedback pointed out a few gaps I hadn't considered, particularly the issue of computing TextBlob sentiment on already-cleaned text in hindsight, stripping stopwords before scoring polarity likely degraded a signal I was trying to preserve. The cross-validation leakage point was also eye-opening; I understood the importance of fitting the vectorizer only on training data, but hadn't thought through the implication of sharing IDF weights across CV folds rather than wrapping everything in a Pipeline. Overall, this project reinforced how easy it is for subtle methodological errors to hide behind strong accuracy numbers, and made me more cautious about treating high performance as a substitute for pipeline correctness.

