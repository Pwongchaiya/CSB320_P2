# Natural Language Processing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob

# Feature extraction
from sklearn.feature_extraction.text import TfidfVectorizer

# Data manipulation
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

# Modeling
from sklearn.ensemble import RandomForestClassifier

# Evaluation
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Model explainability
import shap

# Tree visualization
from sklearn.tree import plot_tree

# Download required NLTK assets (safe to call multiple times)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


# ---------------------------------------------------------------------------
# Data Loading & Exploration
# ---------------------------------------------------------------------------


def load_and_inspect(filepath):
    """
    Load a CSV dataset and print a basic inspection summary including
    shape, column data types, and missing value counts per column.

    Parameters:
        filepath (str): Path to the CSV file.

    Returns:
        pd.DataFrame: The loaded DataFrame.
    """
    df = pd.read_csv(filepath)

    print(f"Shape: {df.shape}")
    print(f"\nColumn dtypes:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")

    return df


def plot_class_distribution(
    df,
    target_col="label",
    negative_label="Real News",
    positive_label="Fake News",
):
    """
    Plot a count chart showing the class distribution of the target column.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        target_col (str): Name of the binary target column
            (0 = real, 1 = fake).
        negative_label (str): Display label for class 0.
            Defaults to 'Real News'.
        positive_label (str): Display label for class 1.
            Defaults to 'Fake News'.

    Returns:
        None: Displays the plot.
    """
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x=target_col, data=df, palette="Set2")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"0 — {negative_label}", f"1 — {positive_label}"])
    plt.title(f"Class Distribution — {target_col}")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# EDA Visualizations (pre-preprocessing — applied to raw text)
# ---------------------------------------------------------------------------


def plot_text_length_distribution(
    df,
    text_col="text",
    target_col="label",
    negative_label="Real News",
    positive_label="Fake News",
):
    """
    Plot a histogram of article word counts broken down by class label.
    Applied to raw text before preprocessing to show natural length
    differences between real and fake articles.

    Long-tail articles are clipped at the 99th percentile to prevent
    a small number of very long articles from compressing the histogram
    and obscuring the distribution shape for the majority of articles.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        text_col (str): Name of the raw text column.
        target_col (str): Name of the binary target column.
        negative_label (str): Display label for class 0.
        positive_label (str): Display label for class 1.

    Returns:
        None: Displays the plot.
    """
    df = df.copy()

    df["word_count"] = df[text_col].str.split().str.len()

    # Clip at 99th percentile to reduce the effect of extreme outliers
    cap = df["word_count"].quantile(0.99)
    df = df[df["word_count"] <= cap]

    label_map = {0: negative_label, 1: positive_label}
    df["class"] = df[target_col].map(label_map)

    plt.figure(figsize=(10, 5))
    sns.histplot(
        data=df,
        x="word_count",
        hue="class",
        bins=50,
        palette="Set2",
        alpha=0.7,
    )
    plt.title("Article Word Count Distribution by Class (raw text)")
    plt.xlabel("Word Count")
    plt.ylabel("Number of Articles")
    plt.tight_layout()
    plt.show()


def plot_text_length_boxplot(
    df,
    text_col="text",
    target_col="label",
    negative_label="Real News",
    positive_label="Fake News",
):
    """
    Plot a side-by-side box plot comparing the word count distributions
    of real vs. fake articles. Box plots show median, interquartile range,
    and outliers, making them more statistically informative than histograms
    for comparing two distributions.

    Applied to raw text before preprocessing.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        text_col (str): Name of the raw text column.
        target_col (str): Name of the binary target column.
        negative_label (str): Display label for class 0.
        positive_label (str): Display label for class 1.

    Returns:
        None: Displays the plot.
    """
    df = df.copy()
    df["word_count"] = df[text_col].str.split().str.len()

    label_map = {0: negative_label, 1: positive_label}
    df["class"] = df[target_col].map(label_map)

    plt.figure(figsize=(7, 5))
    sns.boxplot(
        x="class",
        y="word_count",
        data=df,
        palette="Set2",
        showfliers=False,
    )
    plt.title("Article Word Count by Class — Box Plot (raw text)")
    plt.xlabel("Class")
    plt.ylabel("Word Count")
    plt.tight_layout()
    plt.show()


def plot_text_length_hist_box(
    df,
    text_col="text",
    target_col="label",
    negative_label="Real News",
    positive_label="Fake News",
):
    """
    Plot a side-by-side histogram and boxplot of article word counts by class,
    then print per-class descriptive statistics.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        text_col (str): Name of the raw text column.
        target_col (str): Name of the binary target column.
        negative_label (str): Display label for class 0.
        positive_label (str): Display label for class 1.

    Returns:
        None: Displays the plots and prints summary statistics.
    """
    df = df.copy()
    df["text_length"] = df[text_col].str.split().str.len()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    sns.histplot(
        data=df,
        x="text_length",
        hue=target_col,
        bins=60,
        kde=True,
        palette=["steelblue", "salmon"],
        ax=axes[0],
    )
    axes[0].set_title("Text Length Distribution by Class")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Count")
    axes[0].legend(title="Label", labels=["Fake (1)", "Real (0)"])

    sns.boxplot(
        data=df,
        x=target_col,
        y="text_length",
        palette=["steelblue", "salmon"],
        ax=axes[1],
    )
    axes[1].set_xticklabels([f"0 — {negative_label}", f"1 — {positive_label}"])
    axes[1].set_title("Text Length Boxplot by Class")
    axes[1].set_xlabel("Class")
    axes[1].set_ylabel("Word Count")

    plt.tight_layout()
    plt.show()

    print(df.groupby(target_col)["text_length"].describe().round(1))


def plot_top_words(
    df,
    text_col="text",
    target_col="label",
    negative_label="Real News",
    positive_label="Fake News",
    top_n=20,
):
    """
    Plot two horizontal bar charts showing the top N most frequent words
    in real vs. fake articles, computed on raw text before preprocessing.

    Because stopwords are not removed at this stage, common words like
    'the', 'a', and 'is' will dominate. This is intentional — it illustrates
    why stopword removal is a necessary preprocessing step, which directly
    supports the markdown discussion of preprocessing challenges.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        text_col (str): Name of the raw text column.
        target_col (str): Name of the binary target column.
        negative_label (str): Display label for class 0.
        positive_label (str): Display label for class 1.
        top_n (int): Number of top words to display per class. Defaults to 20.

    Returns:
        None: Displays the plot.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, label_val, label_name, color in zip(
        axes,
        [0, 1],
        [negative_label, positive_label],
        ["#66c2a5", "#fc8d62"],
    ):
        subset = df[df[target_col] == label_val][text_col].dropna()
        text = " ".join(subset.str.lower())
        words = pd.Series(text.split()).value_counts().head(top_n)

        ax.barh(words.index[::-1], words.values[::-1], color=color)
        ax.set_title(f"Top {top_n} Words — {label_name} (raw text)")
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Word")

    plt.suptitle(
        "Most Frequent Words Before Preprocessing", fontsize=14, y=1.01
    )
    plt.tight_layout()
    plt.show()


def plot_wordcloud(
    df,
    text_col="text",
    target_col="label",
    negative_label="Real News",
    positive_label="Fake News",
):
    """
    Generate side-by-side word clouds for real and fake articles using
    raw text before preprocessing. Word size reflects relative frequency
    within each class.

    Word clouds are a visually intuitive complement to the top-words bar
    chart. Because stopwords dominate raw text, the clouds will be heavily
    weighted toward function words — this reinforces why preprocessing is
    necessary and provides a clear visual contrast to post-preprocessing
    TF-IDF feature importance from SHAP.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        text_col (str): Name of the raw text column.
        target_col (str): Name of the binary target column.
        negative_label (str): Display label for class 0.
        positive_label (str): Display label for class 1.

    Returns:
        None: Displays the word clouds side by side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, label_val, label_name, colormap in zip(
        axes,
        [0, 1],
        [negative_label, positive_label],
        ["Greens", "Oranges"],
    ):
        subset = df[df[target_col] == label_val][text_col].dropna()
        text = " ".join(subset.str.lower())
        wc = WordCloud(
            width=800,
            height=400,
            background_color="white",
            colormap=colormap,
            max_words=150,
        ).generate(text)

        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"Word Cloud — {label_name} (raw text)", fontsize=13)

    plt.suptitle("Word Clouds Before Preprocessing", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.show()


def plot_subject_distribution(
    df,
    subject_col="subject",
    target_col="label",
    negative_label="Real News",
    positive_label="Fake News",
):
    """
    Plot a stacked bar chart showing the count of real vs. fake articles
    within each subject category. Only applicable to datasets that include
    a subject column (e.g., fake_news_reduced.csv).

    This visualization reveals whether fake news is concentrated in
    particular topic areas, which can inform feature engineering decisions
    and provides context for interpreting model performance.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        subject_col (str): Name of the subject/category column.
        target_col (str): Name of the binary target column.
        negative_label (str): Display label for class 0.
        positive_label (str): Display label for class 1.

    Returns:
        None: Displays the plot. If subject_col is not in the DataFrame,
              prints a message and returns without plotting.
    """
    if subject_col not in df.columns:
        print(
            f"Column '{subject_col}' not found."
            " Skipping subject distribution plot."
        )
        return

    label_map = {0: negative_label, 1: positive_label}
    df = df.copy()
    df["class"] = df[target_col].map(label_map)

    counts = df.groupby([subject_col, "class"]).size().unstack(fill_value=0)

    counts.plot(
        kind="bar",
        figsize=(12, 5),
        color=["#66c2a5", "#fc8d62"],
        edgecolor="white",
        width=0.7,
    )
    plt.title("Article Count by Subject and Class")
    plt.xlabel("Subject")
    plt.ylabel("Count")
    plt.xticks(rotation=35, ha="right")
    plt.legend(title="Class")
    plt.tight_layout()
    plt.show()


def plot_sentiment_distribution(
    df,
    text_col="text",
    target_col="label",
    title="Sentiment Polarity Distribution by Class (Raw Text)",
):
    """
    Compute TextBlob sentiment polarity on raw text, plot a histogram of
    polarity scores by class, and print per-class descriptive statistics.

    Applied to raw text before preprocessing.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        text_col (str): Name of the raw text column.
        target_col (str): Name of the binary target column.
        title (str): Plot title.

    Returns:
        None: Displays the plot and prints summary statistics.
    """
    sentiment = df[text_col].apply(compute_sentiment)
    plot_df = pd.DataFrame(
        {
            target_col: df[target_col].values,
            "_sentiment_eda": sentiment.values,
        }
    )

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(
        data=plot_df,
        x="_sentiment_eda",
        hue=target_col,
        bins=60,
        kde=True,
        palette={0: "steelblue", 1: "salmon"},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel(
        "TextBlob Polarity  (−1 = most negative, +1 = most positive)"
    )
    ax.set_ylabel("Count")
    ax.legend(title="Label", labels=["Fake (1)", "Real (0)"])
    plt.tight_layout()
    plt.show()

    print(plot_df.groupby(target_col)["_sentiment_eda"].describe().round(4))


# ---------------------------------------------------------------------------
# Text Preprocessing
# ---------------------------------------------------------------------------


NEWS_SOURCE_TOKENS = {
    "reuters",
    "ap",
    "afp",
    "bbc",
    "cnn",
    "msnbc",
    "foxnews",
    "npr",
    "associated",
    "press",
    "newswire",
}

# Instantiated once at module load — not inside the per-row function
_LEMMATIZER = WordNetLemmatizer()
_STOP_WORDS = set(stopwords.words("english")) | NEWS_SOURCE_TOKENS


def preprocess_text(text):
    """
    Clean and normalize a single text string by applying lowercase
    conversion, non-alphabetic character removal, tokenization, stopword
    removal, and lemmatization.

    News agency tokens (e.g. "reuters", "ap") are removed to prevent the
    model from using source identity as a proxy for real vs. fake news.

    This function is intended to be applied row-by-row via DataFrame.apply().

    Parameters:
        text (str): Raw input text.

    Returns:
        str: A single cleaned string of space-joined lemmatized tokens.
    """
    text = str(text).lower()
    text = "".join(
        [char if char.isalpha() or char == " " else " " for char in text]
    )

    tokens = word_tokenize(text)

    tokens = [
        _LEMMATIZER.lemmatize(token)
        for token in tokens
        if token not in _STOP_WORDS and len(token) > 1
    ]

    return " ".join(tokens)


def add_cleaned_text_column(df, text_col="text", cleaned_col="cleaned_text"):
    """
    Apply the full text preprocessing pipeline to a DataFrame column and
    store the result in a new column.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        text_col (str): Name of the column containing raw article text.
        cleaned_col (str): Name to assign to the new cleaned text column.

    Returns:
        pd.DataFrame: A copy of the DataFrame with the new cleaned text column.
    """
    df = df.copy()
    df[cleaned_col] = df[text_col].apply(preprocess_text)
    return df


# ---------------------------------------------------------------------------
# Sentiment Feature
# ---------------------------------------------------------------------------


def compute_sentiment(text):
    """
    Compute the TextBlob polarity sentiment score for a single text string.

    Polarity ranges from -1.0 (most negative) to 1.0 (most positive).
    This function is intended to be applied row-by-row via DataFrame.apply().

    Parameters:
        text (str): Input text string.

    Returns:
        float: Sentiment polarity score between -1.0 and 1.0.
    """
    return TextBlob(str(text)).sentiment.polarity


def add_sentiment_column(
    df, text_col="cleaned_text", sentiment_col="sentiment"
):
    """
    Compute and store a TextBlob sentiment polarity score for each row
    in the specified text column.

    Parameters:
        df (pd.DataFrame): The input DataFrame.
        text_col (str): Name of the column to compute sentiment on.
            Defaults to cleaned_text so sentiment reflects preprocessed text.
        sentiment_col (str): Name to assign to the new sentiment column.

    Returns:
        pd.DataFrame: A copy of the DataFrame with the new sentiment column.
    """
    df = df.copy()
    df[sentiment_col] = df[text_col].apply(compute_sentiment)
    return df


# ---------------------------------------------------------------------------
# Feature Extraction — TF-IDF
# ---------------------------------------------------------------------------


def build_tfidf_features(X_train_text, X_test_text, max_features=5000):
    """
    Fit a TfidfVectorizer on training text and transform both the training
    and test sets. The vectorizer is fit only on training data to prevent
    data leakage into the test set.

    Parameters:
        X_train_text (pd.Series): Training set text column.
        X_test_text (pd.Series): Test set text column.
        max_features (int): Maximum vocabulary size. Defaults to 5000
            as required by the project specification.

    Returns:
        X_train_tfidf (scipy.sparse.csr_matrix): TF-IDF matrix for training.
        X_test_tfidf (scipy.sparse.csr_matrix): TF-IDF matrix for test.
        vectorizer (TfidfVectorizer): The fitted vectorizer object.
    """
    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    return X_train_tfidf, X_test_tfidf, vectorizer


def combine_features(tfidf_matrix, sentiment_series):
    """
    Concatenate a TF-IDF sparse matrix with a sentiment feature column
    by converting the sentiment series to a sparse column matrix and
    appending it horizontally.

    This approach preserves the sparse format of the TF-IDF matrix,
    which is important for memory efficiency given the high dimensionality
    of TF-IDF features.

    Parameters:
        tfidf_matrix (scipy.sparse.csr_matrix): TF-IDF feature matrix.
        sentiment_series (pd.Series or np.ndarray): Sentiment scores aligned
            to the same rows as tfidf_matrix.

    Returns:
        scipy.sparse.csr_matrix: Combined feature matrix of shape
            (n_samples, max_features + 1).
    """
    # Convert sentiment to a sparse column vector for hstack compatibility
    sentiment_sparse = csr_matrix(np.array(sentiment_series).reshape(-1, 1))
    return hstack([tfidf_matrix, sentiment_sparse])


# ---------------------------------------------------------------------------
# Train / Test Split
# ---------------------------------------------------------------------------


def split_data(
    df,
    text_col="cleaned_text",
    sentiment_col=None,
    target_col="label",
    test_size=0.2,
    random_state=42,
):
    """
    Split the DataFrame into training and test sets using stratified
    sampling to preserve the class distribution in both splits.

    Parameters:
        df (pd.DataFrame): The input DataFrame containing cleaned text
            and target columns.
        text_col (str): Name of the cleaned text column.
        sentiment_col (str or None): Name of the sentiment column. Pass
            None (default) when sentiment will be computed after splitting.
        target_col (str): Name of the binary target column.
        test_size (float): Proportion of data to hold out for testing.
            Defaults to 0.2 (80/20 split).
        random_state (int): Random seed for reproducibility.

    Returns:
        When sentiment_col is None (default):
            X_train_text, X_test_text, y_train, y_test

        When sentiment_col is provided:
            X_train_text, X_test_text,
            X_train_sentiment, X_test_sentiment,
            y_train, y_test
    """
    X_text = df[text_col]
    y = df[target_col]

    if sentiment_col is not None:
        X_sentiment = df[sentiment_col]
        (
            X_train_text,
            X_test_text,
            X_train_sentiment,
            X_test_sentiment,
            y_train,
            y_test,
        ) = train_test_split(
            X_text,
            X_sentiment,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        return (
            X_train_text,
            X_test_text,
            X_train_sentiment,
            X_test_sentiment,
            y_train,
            y_test,
        )

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train_text, X_test_text, y_train, y_test


# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------


def train_random_forest(X_train, y_train, n_estimators=200, random_state=42):
    """
    Train a RandomForestClassifier on the provided feature matrix and labels.

    n_estimators is set to 200 by default. This value balances predictive
    stability against runtime cost — forests with fewer than ~100 trees
    tend to show higher variance across runs, while gains beyond 300 trees
    are typically marginal for text classification tasks of this scale.
    n_jobs=-1 enables parallel training across all available CPU cores.

    Parameters:
        X_train (scipy.sparse.csr_matrix or np.ndarray): Combined feature
            matrix (TF-IDF + sentiment).
        y_train (pd.Series): Training labels.
        n_estimators (int): Number of trees in the forest.
        random_state (int): Random seed for reproducibility.

    Returns:
        RandomForestClassifier: The fitted model.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,  # parallelize across all available CPU cores
    )
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_model(
    model,
    X_test,
    y_test,
    negative_label="Real News",
    positive_label="Fake News",
):
    """
    Evaluate a trained model on the test set. Prints a full classification
    report and displays a labeled confusion matrix.

    Parameters:
        model: A fitted sklearn-compatible classifier.
        X_test (scipy.sparse.csr_matrix or np.ndarray): Test feature matrix.
        y_test (pd.Series): True test labels.
        negative_label (str): Display label for class 0.
        positive_label (str): Display label for class 1.

    Returns:
        y_pred (np.ndarray): Predicted labels for the test set.
    """
    y_pred = model.predict(X_test)

    print("Classification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[negative_label, positive_label],
        )
    )

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[negative_label, positive_label],
    )
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix — {model.__class__.__name__}")
    plt.tight_layout()
    plt.show()

    return y_pred


def cross_validate_model(model, X_train, y_train, n_splits=5, random_state=42):
    """
    Run stratified k-fold cross-validation on the training set and print
    per-fold F1 scores along with the mean and standard deviation.

    Stratified folds are used to ensure each fold preserves the class
    distribution of the full training set, which matters for imbalanced
    datasets.

    Parameters:
        model: A fitted or unfitted sklearn-compatible classifier.
        X_train (scipy.sparse.csr_matrix or np.ndarray): Training features.
        y_train (pd.Series): Training labels.
        n_splits (int): Number of cross-validation folds. Defaults to 5.
        random_state (int): Random seed for fold splitting.

    Returns:
        cv_scores (np.ndarray): Array of F1 scores, one per fold.
    """
    cv = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")

    print(f"CV F1 scores per fold: {cv_scores.round(3)}")
    print(f"Mean F1: {cv_scores.mean():.3f} | Std: {cv_scores.std():.3f}")

    return cv_scores


def plot_feature_importances(model, vectorizer, top_n=20, dataset_label=None):
    """
    Plot a horizontal bar chart of the top N Random Forest feature importances
    and print the corresponding ranked DataFrame.

    Feature names are built from the fitted TF-IDF vectorizer vocabulary plus
    a trailing "sentiment" column appended during feature combination.

    Parameters:
        model (RandomForestClassifier): A fitted Random Forest model.
        vectorizer (TfidfVectorizer): The fitted TF-IDF vectorizer whose
            vocabulary defines the first n feature names.
        top_n (int): Number of top features to display. Defaults to 20.
        dataset_label (str or None): Optional dataset name appended to the
            plot title in parentheses (e.g. "WELFake").

    Returns:
        None: Displays the plot and prints the top features DataFrame.
    """
    feature_names = list(vectorizer.get_feature_names_out()) + ["sentiment"]
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:top_n]

    top_features = pd.DataFrame(
        {
            "feature": [feature_names[i] for i in top_indices],
            "importance": importances[top_indices],
        }
    )

    suffix = f" ({dataset_label})" if dataset_label else ""
    title = f"Top {top_n} Feature Importances — Random Forest{suffix}"

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=top_features,
        x="importance",
        y="feature",
        palette="viridis",
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Mean Decrease in Impurity")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.show()

    print(top_features)


# ---------------------------------------------------------------------------
# Model Explainability — SHAP
# ---------------------------------------------------------------------------


def plot_shap_summary(
    model, X_test, vectorizer, max_display=20, positive_label="Fake News"
):
    """
    Generate a SHAP summary plot showing the top features (TF-IDF words
    and sentiment) that drive the model's predictions across the test set.

    Uses TreeExplainer, which is optimized for tree-based models like
    Random Forest and is significantly faster than the model-agnostic
    KernelExplainer. SHAP values are computed for the positive class
    (fake news) only, since binary classification SHAP values for class 0
    are the mirror image of class 1.

    The summary plot shows each feature as a row. Points to the right
    (positive SHAP value) push the prediction toward fake news; points
    to the left push toward real news. Color represents the feature value
    — red means the word appeared frequently in that article, blue means
    it did not.

    Note: This function converts the sparse TF-IDF matrix to a dense
    numpy array internally, which is required by shap.TreeExplainer.
    This increases memory usage temporarily. At 3,000 rows and 5,001
    features this is manageable, but avoid calling this on the full
    WELFake dataset without sampling.

    Parameters:
        model (RandomForestClassifier): A fitted Random Forest model.
        X_test (scipy.sparse.csr_matrix): Combined test feature matrix
            (TF-IDF + sentiment). Must match what the model was trained on.
        vectorizer (TfidfVectorizer): The fitted TF-IDF vectorizer used
            to build feature names for the plot axis labels.
        max_display (int): Number of top features to display in the plot.
            Defaults to 20.
        positive_label (str): Label for the positive class shown in the
            plot title. Defaults to 'Fake News'.

    Returns:
        None: Displays the SHAP summary plot.
    """
    feature_names = list(vectorizer.get_feature_names_out()) + ["sentiment"]

    # TreeExplainer requires a dense array — convert from sparse
    X_test_dense = X_test.toarray()

    explainer = shap.TreeExplainer(model)

    # Compute SHAP values — returns array of shape
    # (n_samples, n_features, n_classes)
    # Index [:, :, 1] selects SHAP values for the positive class (fake news)
    shap_values = explainer.shap_values(X_test_dense)

    shap.summary_plot(
        shap_values[:, :, 1],
        X_test_dense,
        feature_names=feature_names,
        max_display=max_display,
        show=True,
        plot_title=f"SHAP Feature Importance — {positive_label}",
    )


# ---------------------------------------------------------------------------
# Tree Visualization
# ---------------------------------------------------------------------------


def plot_rf_tree(
    model,
    vectorizer,
    tree_index=0,
    max_depth=3,
    negative_label="Real News",
    positive_label="Fake News",
    figsize=(24, 10),
):
    """
    Visualize a single decision tree from a fitted RandomForestClassifier.

    Full trees in a 200-estimator forest trained on 5,001 features can be
    hundreds of levels deep and illegible. max_depth truncates the diagram to
    a readable number of splits while still showing the most important early
    decisions the tree makes.

    Parameters:
        model (RandomForestClassifier): A fitted Random Forest model.
        vectorizer (TfidfVectorizer): The fitted TF-IDF vectorizer used
            to build feature names for the node labels.
        tree_index (int): Which tree in the forest to display (0-indexed).
            Defaults to 0.
        max_depth (int): Maximum depth of the tree diagram. Defaults to 3.
        negative_label (str): Display label for class 0.
            Defaults to 'Real News'.
        positive_label (str): Display label for class 1.
            Defaults to 'Fake News'.
        figsize (tuple): Figure size in inches. Defaults to (24, 10).

    Returns:
        None: Displays the tree diagram.
    """
    n_trees = len(model.estimators_)
    if tree_index >= n_trees:
        raise ValueError(
            f"tree_index {tree_index} is out of range — "
            f"the forest has {n_trees} trees (0 to {n_trees - 1})."
        )

    feature_names = list(vectorizer.get_feature_names_out()) + ["sentiment"]

    estimator = model.estimators_[tree_index]

    fig, ax = plt.subplots(figsize=figsize)
    plot_tree(
        estimator,
        max_depth=max_depth,
        feature_names=feature_names,
        class_names=[negative_label, positive_label],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        ax=ax,
        fontsize=9,
    )
    ax.set_title(
        f"Random Forest — Tree {tree_index} (max_depth={max_depth})",
        fontsize=13,
    )
    plt.tight_layout()
    plt.show()
