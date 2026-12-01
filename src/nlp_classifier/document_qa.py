"""Answer questions about a processed document by retrieving a sentence.

The answer is the document sentence that best matches the question, found in
two steps: rank passages by how well they match the question, then choose the
best sentence within the top passages.

Two ways of measuring a match are available:

- "tfidf" (default): cosine similarity between TF-IDF vectors.
- "bm25": Okapi BM25, a ranking formula from information retrieval.

Run this module to ask questions about a PDF:

    uv run python -m nlp_classifier.document_qa path/to/file.pdf
"""

import argparse
import math
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

from nlp_classifier.document_processor import (
    Document,
    DocumentError,
    process_document,
    split_sentences,
)
from nlp_classifier.preprocessing import preprocess_text


METHODS = ("tfidf", "bm25")
DEFAULT_METHOD = "tfidf"

# Answers scoring below this are treated as not found. Each method's scores
# are spread differently, so each has its own threshold, chosen on the tuning
# questions.
MIN_ANSWER_SCORES = {"tfidf": 0.2, "bm25": 0.25}

# Kept for code that imports the TF-IDF threshold directly.
MIN_ANSWER_SCORE = MIN_ANSWER_SCORES["tfidf"]

# How many of the best-matching passages to search for an answer sentence.
PASSAGES_TO_SEARCH = 3

# How much a sentence's own match counts, compared with its passage's match.
SENTENCE_WEIGHT = 0.5

# Shorter sentences are usually headings, such as "Dividends.", which match a
# single word strongly but do not answer anything.
MIN_ANSWER_WORDS = 4

# BM25 settings, using common values rather than ones tuned on this project's
# few questions. K1 controls how quickly repeating a word stops adding weight,
# and B controls how much longer texts are penalized, from 0 (not at all) to 1.
BM25_K1 = 1.5
BM25_B = 0.75

STEMMER = SnowballStemmer("english")


def tokenize_for_search(text: str) -> list[str]:
    """
    Turn text into search terms.

    Stopwords are removed so that words such as "what" and "is" do not drive
    the match, and words are stemmed so that "scaling" matches "scaled".

    Args:
        text: A question or document text.

    Returns:
        A list of search terms.
    """
    return [
        STEMMER.stem(token)
        for token in preprocess_text(text, remove_stop_words=True)
    ]


class BM25:
    """
    Score texts against a query with Okapi BM25.

    Each query term found in a text adds its IDF times a weight for how often
    it appears. Unlike raw counts, that weight levels off as a word repeats,
    and it is lowered for texts longer than average, since long texts contain
    more words by chance.

    Scores are divided by the highest score the query could reach, so they
    fall between 0 and 1 and can be compared with a fixed threshold.
    """

    def __init__(
        self,
        documents: list[list[str]],
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> None:
        """
        Learn each term's IDF from a collection of texts.

        Args:
            documents: The search terms of each text, such as each passage.
            k1: How quickly repeating a term stops adding weight.
            b: How much longer texts are penalized, from 0 to 1.
        """
        self.k1 = k1
        self.b = b

        # This IDF formula stays positive even for terms in most texts, which
        # matters in a single document that has only a few passages.
        count = len(documents)
        document_frequency = Counter(term for terms in documents for term in set(terms))
        self.idf = {
            term: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def known_terms(self, query: list[str]) -> list[str]:
        """Return the query's terms that appear in the collection, once each."""
        return [term for term in dict.fromkeys(query) if term in self.idf]

    def score(
        self,
        query: list[str],
        texts: list[list[str]],
        average_length: float,
    ) -> np.ndarray:
        """
        Score texts against a query.

        Args:
            query: The query's search terms.
            texts: The search terms of each text to score.
            average_length: The average number of terms in texts of this
                kind, such as all of a document's sentences.

        Returns:
            One score per text, from 0 to 1.
        """
        terms = self.known_terms(query)
        if not terms or average_length <= 0:
            return np.zeros(len(texts))

        # A term's weight approaches k1 + 1 as it repeats, so this is the
        # highest score the query could reach.
        highest = sum(self.idf[term] for term in terms) * (self.k1 + 1)

        scores = np.zeros(len(texts))
        for position, text in enumerate(texts):
            counts = Counter(text)
            length_factor = self.k1 * (1 - self.b + self.b * len(text) / average_length)
            scores[position] = sum(
                self.idf[term] * counts[term] * (self.k1 + 1) / (counts[term] + length_factor)
                for term in terms
                if counts[term]
            )

        return scores / highest


@dataclass(frozen=True)
class Answer:
    """
    A sentence that answers a question.

    Attributes:
        sentence: The best-matching sentence.
        passage: The passage containing the sentence, for more context.
        page_number: The page where the passage starts.
        score: How well the answer matches, from 0 to 1.
    """

    sentence: str
    passage: str
    page_number: int
    score: float


class DocumentIndex:
    """Search a single document for answers to questions."""

    def __init__(
        self,
        document: Document,
        tokenizer: Callable[[str], list[str]] = tokenize_for_search,
        min_score: float | None = None,
        passages_to_search: int = PASSAGES_TO_SEARCH,
        sentence_weight: float = SENTENCE_WEIGHT,
        min_answer_words: int = MIN_ANSWER_WORDS,
        method: str = DEFAULT_METHOD,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> None:
        """
        Build a search index for a document.

        Word importance (IDF) is learned from this document's passages, so a
        word that appears everywhere in the document counts for little.

        Args:
            document: A processed document.
            tokenizer: Turns text into search terms.
            min_score: Answers scoring below this are treated as not found.
                Defaults to the chosen method's threshold.
            passages_to_search: How many top passages to search for sentences.
            sentence_weight: How much a sentence's own match counts, from 0 to
                1. The rest of the score comes from its passage's match.
            min_answer_words: Shorter sentences are never given as answers.
            method: "tfidf" or "bm25".
            k1: BM25's setting for how quickly repeated words stop counting.
            b: BM25's setting for how much longer texts are penalized.

        Raises:
            ValueError: If the method is not one of METHODS.
        """
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}. Choose from: {', '.join(METHODS)}.")

        self.document = document
        self.method = method
        self.min_score = MIN_ANSWER_SCORES[method] if min_score is None else min_score
        self.passages_to_search = passages_to_search
        self.sentence_weight = sentence_weight
        self.tokenizer = tokenizer

        passage_texts = [passage.text for passage in document.passages]

        # Use each passage's original sentences when available, because
        # splitting the joined text again loses heading boundaries.
        self.passage_sentences = [
            [
                sentence
                for sentence in passage.sentences or split_sentences(passage.text)
                if len(sentence.split()) >= min_answer_words
            ]
            for passage in document.passages
        ]

        if method == "bm25":
            self._build_bm25(passage_texts, k1, b)
        else:
            self._build_tfidf(passage_texts)

    def _build_tfidf(self, passage_texts: list[str]) -> None:
        """Learn TF-IDF weights from the passages."""
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.tokenizer,
            lowercase=False,  # The tokenizer already lowercases.
            token_pattern=None,  # Unused because a tokenizer is provided.
            sublinear_tf=True,  # Repeating a word adds less and less weight.
        )

        try:
            self.passage_vectors = self.vectorizer.fit_transform(passage_texts)
        except ValueError:
            # The document has no searchable words, such as only stopwords.
            self.passage_vectors = None

    def _build_bm25(self, passage_texts: list[str], k1: float, b: float) -> None:
        """Learn BM25 weights from the passages and prepare sentence terms."""
        self.passage_terms = [self.tokenizer(text) for text in passage_texts]
        self.sentence_terms = [
            [self.tokenizer(sentence) for sentence in sentences]
            for sentences in self.passage_sentences
        ]
        self.bm25 = BM25(self.passage_terms, k1=k1, b=b)

        # Passages and sentences are scored against the average length of
        # their own kind, so a sentence is not treated as a short passage.
        passage_lengths = [len(terms) for terms in self.passage_terms]
        sentence_lengths = [len(terms) for group in self.sentence_terms for terms in group]
        self.average_passage_length = float(np.mean(passage_lengths)) if passage_lengths else 0.0
        self.average_sentence_length = (
            float(np.mean(sentence_lengths)) if sentence_lengths else 0.0
        )

    def _prepare_question(self, question: str):
        """
        Turn a question into the form the chosen method compares.

        Returns:
            A TF-IDF vector or a list of search terms, or None if the question
            shares no searchable words with the document.
        """
        if self.method == "bm25":
            terms = self.tokenizer(question)
            return terms if self.bm25.known_terms(terms) else None

        if self.passage_vectors is None:
            return None

        vector = self.vectorizer.transform([question])
        return vector if vector.nnz else None

    def _passage_scores(self, query) -> np.ndarray:
        """Score every passage against a prepared question."""
        if self.method == "bm25":
            return self.bm25.score(query, self.passage_terms, self.average_passage_length)

        # TF-IDF vectors have length 1, so a dot product is cosine similarity.
        return (self.passage_vectors @ query.T).toarray().ravel()

    def _sentence_scores(self, query, passage_index: int) -> np.ndarray:
        """Score the sentences of one passage against a prepared question."""
        if self.method == "bm25":
            return self.bm25.score(
                query,
                self.sentence_terms[passage_index],
                self.average_sentence_length,
            )

        vectors = self.vectorizer.transform(self.passage_sentences[passage_index])
        return (vectors @ query.T).toarray().ravel()

    def rank_passages(self, question: str) -> list[tuple[int, float]]:
        """
        Rank every passage by how well it matches a question.

        Args:
            question: The user's question.

        Returns:
            (passage index, score) pairs, best first, or an empty list if the
            question shares no searchable words with the document.
        """
        query = self._prepare_question(question)
        if query is None:
            return []

        scores = self._passage_scores(query)
        order = np.argsort(scores)[::-1]

        return [(int(index), float(scores[index])) for index in order]

    def rank(self, question: str) -> list[Answer]:
        """
        Rank the candidate sentences in the best-matching passages.

        The minimum score is not applied, so this shows how close the right
        sentence came even when no answer would be given.

        Args:
            question: The user's question.

        Returns:
            Candidate answers, best first. A sentence in two overlapping
            passages appears once, with its higher score.
        """
        query = self._prepare_question(question)
        if query is None:
            return []

        passage_scores = self._passage_scores(query)
        top_passages = np.argsort(passage_scores)[::-1][: self.passages_to_search]

        best: dict[str, Answer] = {}
        for index in top_passages:
            if not self.passage_sentences[index]:
                continue

            sentence_scores = self._sentence_scores(query, index)
            passage = self.document.passages[index]

            for sentence, sentence_score in zip(self.passage_sentences[index], sentence_scores):
                score = float(
                    self.sentence_weight * sentence_score
                    + (1 - self.sentence_weight) * passage_scores[index]
                )
                if sentence not in best or score > best[sentence].score:
                    best[sentence] = Answer(sentence, passage.text, passage.page_number, score)

        # Sorting is stable, so tied sentences keep their passage order.
        return sorted(best.values(), key=lambda answer: -answer.score)

    def answer(self, question: str) -> Answer | None:
        """
        Find the sentence that best answers a question.

        Args:
            question: The user's question.

        Returns:
            The best answer, or None if nothing matches well enough.
        """
        ranked = self.rank(question)

        if not ranked or ranked[0].score < self.min_score:
            return None

        return ranked[0]


def main(argv: list[str] | None = None) -> int:
    """
    Ask questions about a PDF in the terminal.

    Args:
        argv: Command-line arguments. Defaults to those given to the program.

    Returns:
        A process exit code, where 0 means success.
    """
    parser = argparse.ArgumentParser(description="Ask questions about a PDF.")
    parser.add_argument("path", help="path to a PDF file")
    parser.add_argument(
        "--method",
        choices=METHODS,
        default=DEFAULT_METHOD,
        help=f"how to match questions to the document (default: {DEFAULT_METHOD})",
    )
    args = parser.parse_args(argv)

    sys.stdout.reconfigure(errors="replace")

    try:
        index = DocumentIndex(process_document(args.path), method=args.method)
    except DocumentError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print('Ask a question, or type "exit" to leave.')
    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        answer = index.answer(question)
        if answer is None:
            print("Answer: I couldn't find that in the document.")
        else:
            print(f"Answer: {answer.sentence}")
            print(f"        [page {answer.page_number}, score {answer.score:.2f}]")

    return 0


if __name__ == "__main__":
    sys.exit(main())
