import csv

import pytest

from nlp_classifier import document_classifier
from nlp_classifier.document_classifier import (
    THEMES,
    ThemePrediction,
    classify_document,
    clean_article,
    compare_models,
    download_ag_news,
    evaluate_model,
    load_ag_news,
    load_model,
    predict_themes,
    save_model,
    tokenize_for_themes,
    train_model,
)
from nlp_classifier.document_processor import Document, Page


# A tiny dataset keeps these tests fast and independent of the download.
EXAMPLES = {
    "World": ["Leaders meet for peace talks", "Election held amid protests",
              "Government signs border treaty", "Ministers discuss refugee crisis",
              "Prime minister visits capital"],
    "Sports": ["Team wins championship game", "Striker scores twice in final",
               "Coach praises defense after win", "Player injured during match",
               "Champions defend league title"],
    "Business": ["Shares fall as profits drop", "Company reports quarterly revenue",
                 "Bank raises interest rates", "Investors buy oil stocks",
                 "Retailer cuts prices to boost sales"],
    "Science and Technology": ["Scientists discover new planet", "Software update fixes security bug",
                               "Researchers study whale behavior", "New computer chip runs faster",
                               "Space probe sends images"],
}
TEXTS = [text for texts in EXAMPLES.values() for text in texts]
LABELS = [theme for theme, texts in EXAMPLES.items() for _ in texts]


@pytest.fixture(scope="module")
def model():
    return train_model(TEXTS * 2, LABELS * 2)


def write_ag_news(folder, split, rows):
    """Write rows of (label, title, description) in AG News CSV format."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{split}.csv").open("w", encoding="utf-8", newline="") as file:
        csv.writer(file, quoting=csv.QUOTE_ALL).writerows(rows)


# clean_article


@pytest.mark.parametrize(
    ("title", "description", "expected"),
    [
        ("Stocks Rise (Reuters)", "Reuters - Shares rose today.", "Stocks Rise. Shares rose today."),
        ("Funds Fell (AP)", "AP - Assets fell by  #36;1.17 billion.", "Funds Fell. Assets fell by $1.17 billion."),
        ("Oil Climbs", " NEW YORK (Reuters) - Oil prices rose.", "Oil Climbs. Oil prices rose."),
        ("Wall St. Bears Claw Back", "Short-sellers are\\seeing green.", "Wall St. Bears Claw Back. Short-sellers are seeing green."),
        ("It#39;s Here", "Fans say quot;wow quot;.", "It's Here. Fans say \"wow \"."),
        (
            "Lucent Profits",
            'Lucent Inc. &lt;A HREF="http://www.investor.reuters.com/q?t=LU.N"&gt;LU.N&lt;/A&gt; rose.',
            "Lucent Profits. Lucent Inc. rose.",
        ),
    ],
)
def test_clean_article_removes_artifacts_and_news_agencies(title, description, expected):
    assert clean_article(title, description) == expected


def test_clean_article_keeps_words_that_only_look_like_bylines():
    assert clean_article("Rates Hold", "The bank held rates steady.") == (
        "Rates Hold. The bank held rates steady."
    )


# Loading and downloading


def test_load_ag_news_returns_clean_texts_and_theme_names(tmp_path):
    write_ag_news(tmp_path, "train", [
        ("2", "Team Wins (AP)", "AP - The team won."),
        ("3", "Stocks Rise", "Shares rose."),
    ])

    texts, themes = load_ag_news("train", tmp_path)

    assert texts == ["Team Wins. The team won.", "Stocks Rise. Shares rose."]
    assert themes == ["Sports", "Business"]


def test_load_ag_news_explains_missing_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="not downloaded"):
        load_ag_news("train", tmp_path)


def test_download_ag_news_fetches_only_missing_files(monkeypatch, tmp_path):
    write_ag_news(tmp_path, "train", [("1", "Talks", "Leaders met.")])
    fetched = []
    monkeypatch.setattr(
        document_classifier.urllib.request,
        "urlretrieve",
        lambda url, path: fetched.append((url, path)),
    )

    download_ag_news(tmp_path)

    assert fetched == [(document_classifier.AG_NEWS_URL.format(split="test"), tmp_path / "test.csv")]


def test_every_ag_news_label_has_a_theme():
    assert sorted(THEMES) == [1, 2, 3, 4]


# Training and prediction


def test_tokenize_for_themes_removes_stopwords():
    assert tokenize_for_themes("The team won the game") == ["team", "game"]


def test_predict_themes_returns_every_theme_most_likely_first(model):
    predictions = predict_themes(model, "The striker scored in the championship match")

    assert predictions[0].theme == "Sports"
    assert [p.probability for p in predictions] == sorted(
        (p.probability for p in predictions), reverse=True
    )
    assert sum(p.probability for p in predictions) == pytest.approx(1)
    assert {p.theme for p in predictions} == set(EXAMPLES)


def test_classify_document_uses_the_whole_document(model):
    pages = [Page(1, "Shares fell and profits dropped."), Page(2, "Investors sold oil stocks.")]
    document = Document("report.pdf", 2, pages, [])

    predictions = classify_document(model, document)

    assert predictions == predict_themes(
        model, "Shares fell and profits dropped. Investors sold oil stocks."
    )
    assert predictions[0].theme == "Business"


def test_compare_models_includes_baseline_and_candidates():
    results = compare_models(TEXTS * 4, LABELS * 4)

    assert set(results["model"]) == {
        "Baseline (most frequent)",
        "Multinomial Naive Bayes",
        "Logistic Regression",
        "Linear SVM",
    }
    assert results["macro_f1"].is_monotonic_decreasing


def test_evaluate_model_counts_every_article(model):
    _, matrix = evaluate_model(model, TEXTS, LABELS)

    assert list(matrix.index) == list(THEMES.values())
    assert matrix.to_numpy().sum() == len(TEXTS)


def test_saved_model_makes_same_prediction_after_loading(model, tmp_path):
    path = tmp_path / "nested" / "themes.joblib"

    save_model(model, path)

    assert predict_themes(load_model(path), "Bank raises rates") == predict_themes(
        model, "Bank raises rates"
    )


def test_theme_prediction_is_comparable():
    assert ThemePrediction("World", 0.5) == ThemePrediction("World", 0.5)
