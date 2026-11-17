"""Train, evaluate, save, and use a classifier for a document's main theme.

The classifier is trained on the AG News dataset, which labels news articles
with one of four themes: World, Sports, Business, and Science and Technology.

Run this module to download the dataset, compare models, and train the final
classifier:

    uv run python -m nlp_classifier.document_classifier
"""

import csv
import html
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from nlp_classifier.document_processor import Document
from nlp_classifier.intent_classifier import PROJECT_ROOT
from nlp_classifier.preprocessing import preprocess_text


DATASET_FOLDER = PROJECT_ROOT / "data" / "datasets" / "ag_news"
MODEL_PATH = PROJECT_ROOT / "models" / "document_classifier.joblib"

# AG News, as published with the paper "Character-level Convolutional
# Networks for Text Classification" (Zhang, Zhao, and LeCun, 2015).
AG_NEWS_URL = (
    "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/"
    "data/ag_news_csv/{split}.csv"
)

# AG News labels each article with a number from 1 to 4.
THEMES = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Science and Technology",
}

# Share of the training articles held back to compare models.
VALIDATION_SHARE = 0.1
RANDOM_STATE = 42

# Words in fewer documents than this are ignored, which removes typos and
# very rare names that cannot help classify new documents.
MIN_DOCUMENT_FREQUENCY = 2

# Below this probability, the top theme is reported as uncertain.
CONFIDENT_PROBABILITY = 0.5

# A second theme at or above this probability is mentioned as the runner-up.
RUNNER_UP_PROBABILITY = 0.2


@dataclass(frozen=True)
class ThemePrediction:
    """A theme and the model's probability for it."""

    theme: str
    probability: float


def download_ag_news(folder: Path = DATASET_FOLDER) -> None:
    """
    Download the AG News training and test files, if they are missing.

    Args:
        folder: Where to save the files.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    for split in ["train", "test"]:
        path = folder / f"{split}.csv"
        if not path.exists():
            print(f"Downloading AG News {split} set...")
            urllib.request.urlretrieve(AG_NEWS_URL.format(split=split), path)


def clean_article(title: str, description: str) -> str:
    """
    Combine an AG News headline and description into clean text.

    The raw text contains leftover line breaks shown as backslashes, broken
    HTML codes such as "#39;", web links, and news agency names such as
    "(Reuters)". Links and agency names are removed because they would teach
    the model that, for example, "Reuters" means business news, which does
    not help with other documents.

    Args:
        title: The article's headline.
        description: The article's first sentence or two.

    Returns:
        The cleaned text.
    """
    title = _clean_html(title).strip()
    description = _clean_html(description).strip()

    # Remove a source at the end of a headline, such as "(Reuters)".
    title = re.sub(r"\s*\([^)]{1,40}\)\s*$", "", title)

    # Remove a byline at the start of a description, such as "Reuters - ",
    # "AP - ", or "LONDON (Reuters) - ".
    description = re.sub(
        r"^(?:[A-Z][A-Za-z.'&/]*(?:[ ,]+[A-Z][A-Za-z.'&/]*){0,3}\s*)?"
        r"(?:\([^)]{1,40}\)\s*)?-{1,2}\s+",
        "",
        description,
    )

    text = f"{title}. {description}"
    text = re.sub(r"\s*\((?:AP|AFP|Reuters|Canadian Press)\)", "", text)

    return " ".join(text.split())


def _clean_html(text: str) -> str:
    """Repair HTML codes and remove links, tags, and stray backslashes."""
    # Repair HTML codes that are missing their "&", such as "#39;".
    text = re.sub(r"(?<!&)#(\d+);", r"&#\1;", text)
    text = re.sub(r"(?<!&)\b(quot|amp|lt|gt);", r"&\1;", text)
    text = html.unescape(text)

    # Remove links along with their text, such as stock ticker links.
    text = re.sub(r"<a\b[^>]*>.*?</a>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)

    return text.replace("\\", " ")


def load_ag_news(
    split: str,
    folder: Path = DATASET_FOLDER,
) -> tuple[list[str], list[str]]:
    """
    Load AG News articles and their themes.

    Args:
        split: "train" or "test".
        folder: Where the downloaded files are.

    Returns:
        Parallel lists of cleaned article texts and theme names.

    Raises:
        FileNotFoundError: If the dataset has not been downloaded.
    """
    path = Path(folder) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"AG News is not downloaded. Run: uv run python -m "
            f"nlp_classifier.document_classifier"
        )

    texts, themes = [], []
    with path.open(encoding="utf-8", newline="") as file:
        for label, title, description in csv.reader(file):
            texts.append(clean_article(title, description))
            themes.append(THEMES[int(label)])

    return texts, themes


def tokenize_for_themes(text: str) -> list[str]:
    """
    Turn text into words for theme classification.

    Stopwords are removed because a document's theme depends on its content
    words, not words such as "the" and "of".

    Args:
        text: Document text.

    Returns:
        A list of words.
    """
    return preprocess_text(text, remove_stop_words=True)


def build_pipeline(classifier: BaseEstimator | None = None) -> Pipeline:
    """
    Build a TF-IDF and classifier pipeline.

    Args:
        classifier: The classifier to use. Defaults to Logistic Regression,
            which provides the probabilities used for confidence checks.

    Returns:
        An untrained scikit-learn pipeline.
    """
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_for_themes,
        lowercase=False,  # The tokenizer already lowercases.
        token_pattern=None,  # Unused because a tokenizer is provided.
        min_df=MIN_DOCUMENT_FREQUENCY,
        sublinear_tf=True,  # Repeating a word adds less and less weight.
    )

    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def compare_models(texts: list[str], themes: list[str]) -> pd.DataFrame:
    """
    Compare a baseline and candidate models on a validation split.

    The training articles are too many for repeated cross-validation to be
    quick, and a single held-back share of 12,000 articles gives a stable
    score.

    Args:
        texts: Training article texts.
        themes: Theme for each article.

    Returns:
        Accuracy and macro-F1 per model, best first.
    """
    train_texts, validation_texts, train_themes, validation_themes = train_test_split(
        texts,
        themes,
        test_size=VALIDATION_SHARE,
        stratify=themes,
        random_state=RANDOM_STATE,
    )

    # Fit the vocabulary once and reuse it for every model.
    vectorizer = build_pipeline().named_steps["tfidf"]
    train_matrix = vectorizer.fit_transform(train_texts)
    validation_matrix = vectorizer.transform(validation_texts)

    candidates = {
        "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM": LinearSVC(),
    }

    rows = []
    for name, classifier in candidates.items():
        predictions = classifier.fit(train_matrix, train_themes).predict(validation_matrix)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(validation_themes, predictions),
                "macro_f1": f1_score(validation_themes, predictions, average="macro"),
            }
        )

    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def train_model(texts: list[str], themes: list[str]) -> Pipeline:
    """Train the default pipeline on all of the provided articles."""
    return build_pipeline().fit(texts, themes)


def evaluate_model(
    model: Pipeline,
    texts: list[str],
    themes: list[str],
) -> tuple[str, pd.DataFrame]:
    """
    Evaluate a trained model on held-out articles.

    Args:
        model: A trained pipeline.
        texts: Article texts the model did not train on.
        themes: Theme for each article.

    Returns:
        A per-theme text report and a confusion matrix, where rows are the
        true themes and columns are the predicted themes.
    """
    predictions = model.predict(texts)
    names = list(THEMES.values())

    report = classification_report(themes, predictions, digits=3)
    matrix = pd.DataFrame(
        confusion_matrix(themes, predictions, labels=names),
        index=names,
        columns=names,
    )

    return report, matrix


def predict_themes(model: Pipeline, text: str) -> list[ThemePrediction]:
    """
    Predict the themes of a text.

    Args:
        model: A trained pipeline that supports predict_proba.
        text: The text to classify.

    Returns:
        Every theme with its probability, most likely first.
    """
    probabilities = model.predict_proba([text])[0]
    order = np.argsort(probabilities)[::-1]

    return [
        ThemePrediction(str(model.classes_[index]), float(probabilities[index]))
        for index in order
    ]


def classify_document(model: Pipeline, document: Document) -> list[ThemePrediction]:
    """
    Predict the themes of a processed document as a whole.

    The text of every page is classified together. Long documents contain
    many clue words, so the top theme's probability is often close to 100%.

    Args:
        model: A trained pipeline that supports predict_proba.
        document: A processed document.

    Returns:
        Every theme with its probability, most likely first.
    """
    return predict_themes(model, " ".join(page.text for page in document.pages))


def save_model(model: Pipeline, path: Path = MODEL_PATH) -> None:
    """Save a trained model, creating its folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    """Load a trained model. Only load model files that you trust."""
    return joblib.load(path)


def main() -> int:
    """Download the dataset, compare models, and save the final classifier."""
    sys.stdout.reconfigure(errors="replace")

    download_ag_news()
    texts, themes = load_ag_news("train")
    test_texts, test_themes = load_ag_news("test")
    print(f"Loaded {len(texts)} training and {len(test_texts)} test articles.\n")

    print(f"Model comparison ({VALIDATION_SHARE:.0%} of training articles held back):")
    print(compare_models(texts, themes).round(3).to_string(index=False))

    model = train_model(texts, themes)
    report, matrix = evaluate_model(model, test_texts, test_themes)
    print("\nLogistic Regression on the AG News test set:")
    print(report)
    print("Confusion matrix (rows are true, columns are predicted):")
    print(matrix.to_string())

    save_model(model)
    print(f"\nSaved final model to {MODEL_PATH}")

    return 0


if __name__ == "__main__":
    # Run main from the imported module rather than "__main__", so the saved
    # model refers to nlp_classifier.document_classifier.tokenize_for_themes
    # and can be loaded by other programs, such as the chatbot.
    from nlp_classifier import document_classifier

    sys.exit(document_classifier.main())
