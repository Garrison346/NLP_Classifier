import pytest

from nlp_classifier import document_qa
from nlp_classifier.document_processor import Document, DocumentError, Page, Passage
from nlp_classifier.document_qa import (
    BM25,
    METHODS,
    MIN_ANSWER_SCORES,
    DocumentIndex,
    main,
    tokenize_for_search,
)


def make_document(*passages):
    """Create a document from (page number, sentences) pairs."""
    built = [
        Passage(" ".join(sentences), page_number, tuple(sentences))
        for page_number, sentences in passages
    ]
    pages = [Page(p.page_number, p.text) for p in built]

    return Document("notes.pdf", max(p.page_number for p in built), pages, built)


ORCA_DOCUMENT = make_document(
    (
        1,
        [
            "The orca is also called the killer whale.",
            "Its scientific name is Orcinus orca.",
            "Orcas live in every ocean on Earth.",
        ],
    ),
    (
        2,
        [
            "A thick layer of blubber keeps orcas warm in cold water.",
            "Females can live for ninety years or more.",
            "Orcas hunt seals, fish, and sometimes other whales.",
        ],
    ),
    (
        3,
        [
            "Boat noise can interfere with how orcas communicate.",
            "Pollution can build up in the bodies of top predators.",
            "People can help by following whale-watching rules.",
        ],
    ),
)


@pytest.fixture(params=METHODS)
def method(request):
    """Run a test once with each search method."""
    return request.param


@pytest.fixture
def index(method):
    return DocumentIndex(ORCA_DOCUMENT, method=method)


# tokenize_for_search


def test_tokenize_for_search_removes_stopwords_and_stems():
    assert tokenize_for_search("What is scaling the data?") == ["scale", "data"]


def test_tokenize_for_search_matches_word_forms():
    assert tokenize_for_search("scaled") == tokenize_for_search("scaling")


# BM25


def test_bm25_gives_rarer_terms_higher_idf():
    bm25 = BM25([["orca", "whale"], ["orca", "seal"], ["orca", "fish"]])

    assert bm25.idf["whale"] > bm25.idf["orca"] > 0


def test_bm25_known_terms_skips_unknown_and_repeated_terms():
    bm25 = BM25([["orca", "whale"]])

    assert bm25.known_terms(["whale", "shark", "whale", "orca"]) == ["whale", "orca"]


def test_bm25_scores_fall_between_zero_and_one():
    bm25 = BM25([["orca", "whale"], ["seal"]])

    scores = bm25.score(["orca", "whale"], [["orca", "whale"], ["seal"]], 1.5)

    assert 0 < scores[0] < 1
    assert scores[1] == 0


def test_bm25_repeating_a_term_adds_less_and_less():
    bm25 = BM25([["orca"], ["seal"]])

    once, twice, three_times = bm25.score(
        ["orca"],
        [["orca"], ["orca", "orca"], ["orca", "orca", "orca"]],
        average_length=1,
    )

    assert once < twice < three_times
    assert three_times - twice < twice - once


def test_bm25_lowers_scores_of_longer_texts():
    bm25 = BM25([["orca"], ["seal"]])

    short, long = bm25.score(["orca"], [["orca", "fin"], ["orca", "fin", "pod", "tail"]], 3)

    assert short > long


def test_bm25_ignores_length_when_b_is_zero():
    bm25 = BM25([["orca"], ["seal"]], b=0)

    short, long = bm25.score(["orca"], [["orca", "fin"], ["orca", "fin", "pod", "tail"]], 3)

    assert short == long


def test_bm25_scores_zero_without_known_terms():
    bm25 = BM25([["orca"]])

    assert bm25.score(["shark"], [["orca"]], 1).tolist() == [0]


# DocumentIndex


def test_index_rejects_unknown_method():
    with pytest.raises(ValueError, match="Unknown method"):
        DocumentIndex(ORCA_DOCUMENT, method="magic")


def test_index_uses_each_methods_own_threshold(method):
    assert DocumentIndex(ORCA_DOCUMENT, method=method).min_score == MIN_ANSWER_SCORES[method]


# DocumentIndex.answer


def test_answer_returns_best_sentence_and_page(index):
    answer = index.answer("What keeps orcas warm?")

    assert answer.sentence == "A thick layer of blubber keeps orcas warm in cold water."
    assert answer.page_number == 2
    assert "Females can live" in answer.passage
    assert 0 < answer.score <= 1


def test_answer_finds_sentence_using_different_word_forms(index):
    answer = index.answer("How does noise from boats affect communication?")

    assert answer.sentence.startswith("Boat noise")


def test_answer_returns_none_for_unrelated_question(index):
    assert index.answer("Who won the football championship?") is None


@pytest.mark.parametrize("question", ["", "   ", "What is it?", "??"])
def test_answer_returns_none_without_searchable_words(index, question):
    assert index.answer(question) is None


def test_answer_returns_none_below_minimum_score(method):
    index = DocumentIndex(ORCA_DOCUMENT, min_score=1.0, method=method)

    assert index.answer("What keeps orcas warm?") is None


def test_answer_skips_short_heading_sentences(method):
    document = make_document(
        (1, ["Dividends.", "The board paid dividends of five dollars per share."]),
    )

    answer = DocumentIndex(document, method=method).answer("How much were the dividends?")

    assert answer.sentence == "The board paid dividends of five dollars per share."


def test_answer_uses_passage_sentences_instead_of_splitting_text_again(method):
    passage = Passage(
        "How people can help Support marine conservation efforts today.",
        1,
        ("How people can help", "Support marine conservation efforts today."),
    )
    document = Document("guide.pdf", 1, [Page(1, passage.text)], [passage])

    answer = DocumentIndex(document, method=method).answer(
        "How can people support conservation?"
    )

    assert answer.sentence == "Support marine conservation efforts today."


def test_answer_splits_passage_text_when_sentences_are_missing(method):
    passage = Passage("Cats sleep a lot every day. Dogs bark at the mail carrier.", 1)
    document = Document("pets.pdf", 1, [Page(1, passage.text)], [passage])

    answer = DocumentIndex(document, method=method).answer("Why do dogs bark?")

    assert answer.sentence == "Dogs bark at the mail carrier."


def test_answer_returns_none_for_document_without_searchable_words(method):
    document = make_document((1, ["It is what it is.", "This is that."]))

    assert DocumentIndex(document, method=method).answer("What is it?") is None


# DocumentIndex.rank and rank_passages


def test_rank_lists_candidates_best_first_and_matches_answer(index):
    ranked = index.rank("What keeps orcas warm?")
    scores = [candidate.score for candidate in ranked]

    assert scores == sorted(scores, reverse=True)
    assert ranked[0] == index.answer("What keeps orcas warm?")


def test_rank_ignores_minimum_score(method):
    index = DocumentIndex(ORCA_DOCUMENT, min_score=1.0, method=method)

    assert index.rank("What keeps orcas warm?")[0].sentence.startswith("A thick layer")


def test_rank_lists_sentences_shared_by_overlapping_passages_once(method):
    shared = "Orcas hunt seals in cold water."
    document = make_document(
        (1, ["Orcas live in pods.", shared]),
        (1, [shared, "Pods share food with each other."]),
    )

    ranked = DocumentIndex(document, method=method).rank("What do orcas hunt?")

    assert [candidate.sentence for candidate in ranked].count(shared) == 1


def test_rank_searches_only_the_top_passages(method):
    index = DocumentIndex(ORCA_DOCUMENT, passages_to_search=1, method=method)

    ranked = index.rank("What keeps orcas warm?")

    assert {candidate.page_number for candidate in ranked} == {2}


def test_rank_passages_puts_best_match_first(index):
    ranked = index.rank_passages("What keeps orcas warm?")

    assert ranked[0][0] == 1
    assert len(ranked) == len(ORCA_DOCUMENT.passages)


def test_rank_passages_is_empty_without_searchable_words(index):
    assert index.rank_passages("What is it?") == []


# main


def test_main_answers_questions_until_exit(monkeypatch, capsys):
    monkeypatch.setattr(document_qa, "process_document", lambda path: ORCA_DOCUMENT)
    lines = iter(["What keeps orcas warm?", "", "Who won the football championship?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))

    assert main(["notes.pdf"]) == 0

    output = capsys.readouterr().out
    assert "Answer: A thick layer of blubber keeps orcas warm" in output
    assert "[page 2, score" in output
    assert "I couldn't find that in the document." in output


def test_main_uses_chosen_method(monkeypatch, capsys):
    monkeypatch.setattr(document_qa, "process_document", lambda path: ORCA_DOCUMENT)
    created = []
    original = document_qa.DocumentIndex

    def record(document, method):
        created.append(method)
        return original(document, method=method)

    monkeypatch.setattr(document_qa, "DocumentIndex", record)
    monkeypatch.setattr("builtins.input", lambda prompt: "exit")

    assert main(["notes.pdf", "--method", "bm25"]) == 0
    assert created == ["bm25"]


def test_main_reports_document_errors(monkeypatch, capsys):
    def fail(path):
        raise DocumentError("Could not find the file: missing.pdf")

    monkeypatch.setattr(document_qa, "process_document", fail)

    assert main(["missing.pdf"]) == 1
    assert "Could not find the file" in capsys.readouterr().err
