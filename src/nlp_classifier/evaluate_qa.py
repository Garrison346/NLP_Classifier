"""Score document Q&A on a file of questions with known answers.

The questions file is JSON, normally kept in data/documents/ so it is not
published with the documents it quotes:

    {"questions": [
        {"document": "report.pdf", "question": "...", "answer": "a phrase the
         right sentence contains, or null if the document has no answer",
         "split": "tune" or "test"}
    ]}

Choose settings using the "tune" questions, then check them once on the
"test" questions, so the final score is not inflated by tuning:

    uv run python -m nlp_classifier.evaluate_qa data/documents/qa_eval.json

Add --method bm25 to score BM25 instead of TF-IDF.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from nlp_classifier.document_processor import DocumentError, process_document
from nlp_classifier.document_qa import (
    DEFAULT_METHOD,
    METHODS,
    MIN_ANSWER_SCORES,
    PASSAGES_TO_SEARCH,
    DocumentIndex,
)
from nlp_classifier.intent_classifier import PROJECT_ROOT


DOCUMENTS_FOLDER = PROJECT_ROOT / "data" / "documents"

# Ranking results are reported for the answer at these positions or better.
RANKS_REPORTED = (1, 3, 5)


@dataclass(frozen=True)
class EvaluationResult:
    """
    How well Q&A did on a set of questions.

    Attributes:
        correct: Answerable questions given a sentence containing the answer.
        answerable: The number of answerable questions.
        wrong: Answerable questions given a sentence without the answer.
        rejected: Unanswerable questions correctly given no answer.
        unanswerable: The number of unanswerable questions.
        found_in_passages: Answerable questions whose answer is in one of the
            passages searched, the most that sentence ranking could get right.
        ranked_within: For each rank in RANKS_REPORTED, the answerable
            questions whose answer is in a sentence at that rank or better.
            The minimum score is ignored here.
    """

    correct: int
    answerable: int
    wrong: int
    rejected: int
    unanswerable: int
    found_in_passages: int
    ranked_within: dict[int, int]


def load_questions(path: str | Path, split: str = "all") -> list[dict]:
    """
    Load evaluation questions.

    Args:
        path: Path to the questions file.
        split: "tune", "test", or "all".

    Returns:
        The questions in the chosen split.
    """
    questions = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]

    return [q for q in questions if split == "all" or q["split"] == split]


def answer_rank(index: DocumentIndex, question: str, expected: str) -> int | None:
    """
    Find where the first sentence containing the answer is ranked.

    Args:
        index: The document's search index.
        question: The question.
        expected: A phrase the right sentence contains.

    Returns:
        The rank, starting at 1, or None if no candidate contains the answer.
    """
    for rank, candidate in enumerate(index.rank(question), start=1):
        if expected.lower() in candidate.sentence.lower():
            return rank

    return None


def answer_in_passages(index: DocumentIndex, question: str, expected: str) -> bool:
    """Check whether a sentence containing the answer is in a searched passage."""
    searched = index.rank_passages(question)[: index.passages_to_search]

    return any(
        expected.lower() in sentence.lower()
        for passage_index, _ in searched
        for sentence in index.passage_sentences[passage_index]
    )


def evaluate(
    questions: list[dict],
    documents_folder: str | Path = DOCUMENTS_FOLDER,
    min_score: float | None = None,
    method: str = DEFAULT_METHOD,
) -> EvaluationResult:
    """
    Score Q&A on a list of questions.

    Each document is processed once, no matter how many questions use it.

    Args:
        questions: Questions from load_questions.
        documents_folder: The folder containing the documents.
        min_score: Answers scoring below this are treated as not found.
            Defaults to the method's threshold.
        method: "tfidf" or "bm25".

    Returns:
        The evaluation result.

    Raises:
        DocumentError: If a document cannot be processed.
    """
    indexes: dict[str, DocumentIndex] = {}
    correct = wrong = rejected = answerable = unanswerable = found_in_passages = 0
    ranked_within = dict.fromkeys(RANKS_REPORTED, 0)

    for item in questions:
        name = item["document"]
        if name not in indexes:
            document = process_document(Path(documents_folder) / name)
            indexes[name] = DocumentIndex(document, min_score=min_score, method=method)

        index = indexes[name]
        question = item["question"]
        answer = index.answer(question)
        expected = item["answer"]

        if expected is None:
            unanswerable += 1
            rejected += answer is None
            continue

        answerable += 1
        if answer is not None and expected.lower() in answer.sentence.lower():
            correct += 1
        elif answer is not None:
            wrong += 1

        found_in_passages += answer_in_passages(index, question, expected)

        rank = answer_rank(index, question, expected)
        for limit in RANKS_REPORTED:
            ranked_within[limit] += rank is not None and rank <= limit

    return EvaluationResult(
        correct,
        answerable,
        wrong,
        rejected,
        unanswerable,
        found_in_passages,
        ranked_within,
    )


def main(argv: list[str] | None = None) -> int:
    """
    Score Q&A from the command line.

    Args:
        argv: Command-line arguments. Defaults to those given to the program.

    Returns:
        A process exit code, where 0 means success.
    """
    parser = argparse.ArgumentParser(description="Score document Q&A.")
    parser.add_argument("questions", help="path to a questions JSON file")
    parser.add_argument(
        "--split",
        choices=["tune", "test", "all"],
        default="tune",
        help='questions to use (default: "tune")',
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default=DEFAULT_METHOD,
        help=f"how to match questions to the document (default: {DEFAULT_METHOD})",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="answer threshold (default: the method's own threshold)",
    )
    parser.add_argument(
        "--documents",
        default=DOCUMENTS_FOLDER,
        help="folder containing the documents (default: data/documents)",
    )
    args = parser.parse_args(argv)

    min_score = MIN_ANSWER_SCORES[args.method] if args.min_score is None else args.min_score

    try:
        result = evaluate(
            load_questions(args.questions, args.split),
            documents_folder=args.documents,
            min_score=min_score,
            method=args.method,
        )
    except (OSError, KeyError, ValueError, DocumentError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    total = result.answerable
    print(f"Split: {args.split}, method {args.method}, minimum score {min_score}")
    print(f"Correct answers: {result.correct} of {total}")
    print(f"Wrong answers shown: {result.wrong}")
    print(
        f"Unanswerable questions given no answer: "
        f"{result.rejected} of {result.unanswerable}"
    )
    print("\nRanking, ignoring the minimum score:")
    print(
        f"Answer in the {PASSAGES_TO_SEARCH} passages searched: "
        f"{result.found_in_passages} of {total}"
    )
    for limit, count in result.ranked_within.items():
        place = "ranked first" if limit == 1 else f"in the top {limit} sentences"
        print(f"Answer {place}: {count} of {total}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
