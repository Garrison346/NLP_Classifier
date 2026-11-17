"""Turn user messages into chatbot replies.

This module does not read from or print to the terminal, so the command line
and a future user interface can share the same logic.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

from sklearn.pipeline import Pipeline

from nlp_classifier.document_classifier import (
    CONFIDENT_PROBABILITY,
    RUNNER_UP_PROBABILITY,
    ThemePrediction,
    classify_document,
)
from nlp_classifier.document_processor import Document, DocumentError, process_document
from nlp_classifier.document_qa import Answer, DocumentIndex
from nlp_classifier.summarizer import summarize
from nlp_classifier.intent_classifier import (
    INTENTS_PATH,
    UNKNOWN_INTENT,
    IntentPrediction,
    predict_intent,
)


QUESTION_INTENT = "ask_document_question"
SUMMARY_INTENT = "summarize_document"
THEME_INTENT = "classify_document"

UNKNOWN_REPLY = "Sorry, I didn't understand that. Type \"help\" to see what I can do."

# Shown for the "help" command, which does not use the intent classifier.
HELP_TEXT = (
    "I can answer questions about a PDF, summarize it, and identify its main "
    "theme. Type \"load\" followed by its path, then ask me about it, ask for "
    "a summary, or ask what it is about. Type \"exit\" to leave."
)
NO_DOCUMENT_REPLY = (
    "Load a PDF first by typing \"load\" followed by its path, "
    "for example: load data/documents/report.pdf"
)
NOT_FOUND_REPLY = "I couldn't find the answer to that in {name}."
MISSING_NLTK_DATA_REPLY = (
    "Answering questions needs NLTK's stopword data. "
    "Download it with: uv run python -m nltk.downloader stopwords"
)
NO_SUMMARY_REPLY = "{name} has no sentences long enough to summarize."
NO_THEME_MODEL_REPLY = (
    "Identifying a document's theme needs a trained model. Train one with: "
    "uv run python -m nlp_classifier.document_classifier"
)


@dataclass(frozen=True)
class ChatReply:
    """
    The chatbot's reply and how it was chosen.

    Attributes:
        text: The reply to show the user.
        prediction: The intent prediction for the message.
        answer: The document answer behind the reply, if there was one.
    """

    text: str
    prediction: IntentPrediction
    answer: Answer | None = None


def load_responses(path: Path = INTENTS_PATH) -> dict[str, list[str]]:
    """
    Load fixed responses from an intents JSON file.

    Args:
        path: Path to the intents file.

    Returns:
        A mapping of intent tags to their responses. Intents without
        responses are left out.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    return {
        intent["tag"]: intent["responses"]
        for intent in data["intents"]
        if intent.get("responses")
    }


def reply_details(reply: ChatReply) -> str:
    """
    Describe how a reply was chosen, for debugging.

    Args:
        reply: The chatbot's reply.

    Returns:
        The predicted intent, the top guess if it was rejected, the
        confidence, and the document answer's score if there was one.
    """
    prediction = reply.prediction
    details = [prediction.intent]

    if prediction.intent != prediction.top_guess:
        details.append(f"top guess {prediction.top_guess}")

    details.append(f"confidence {prediction.confidence:.2f}")

    if reply.answer is not None:
        details.append(f"answer score {reply.answer.score:.2f}")

    return ", ".join(details)


def format_answer(answer: Answer) -> str:
    """Format a document answer with the page it came from."""
    return f"{answer.sentence} (page {answer.page_number})"


def describe_themes(predictions: list[ThemePrediction]) -> str:
    """
    Describe a document's predicted themes.

    Args:
        predictions: Themes with probabilities, most likely first.

    Returns:
        The top theme, the runner-up if it is also likely, or a statement of
        uncertainty if no theme is likely enough.
    """
    top, runner_up = predictions[0], predictions[1]
    top_text = f"{top.theme} ({top.probability:.0%})"
    runner_up_text = f"{runner_up.theme} ({runner_up.probability:.0%})"

    if top.probability < CONFIDENT_PROBABILITY:
        return (
            f"I'm not sure what this document is mainly about. My best guess "
            f"is {top_text}, followed by {runner_up_text}."
        )

    text = f"This document is most likely about {top_text}."
    if runner_up.probability >= RUNNER_UP_PROBABILITY:
        text += f" Next most likely: {runner_up_text}."

    return text


class Chatbot:
    """Choose a reply for each user message."""

    def __init__(
        self,
        model: Pipeline,
        responses: dict[str, list[str]],
        theme_model: Pipeline | None = None,
        no_document_reply: str = NO_DOCUMENT_REPLY,
    ) -> None:
        """
        Create a chatbot with no document loaded.

        Args:
            model: A trained intent classifier.
            responses: Fixed responses for each intent.
            theme_model: A trained document theme classifier, or None if it
                has not been trained.
            no_document_reply: What to say when a request needs a document
                but none is loaded, since each interface loads documents in
                its own way.
        """
        self.model = model
        self.responses = responses
        self.theme_model = theme_model
        self.no_document_reply = no_document_reply
        self.document: Document | None = None
        self.document_name: str | None = None
        self.index: DocumentIndex | None = None

    def load_document(self, path: str | Path) -> str:
        """
        Load a PDF so that questions can be answered from it.

        The previous document stays loaded if the new one cannot be read.

        Args:
            path: Path to the PDF.

        Returns:
            A message saying whether the document was loaded.
        """
        try:
            document = process_document(path)
            index = DocumentIndex(document)
        except DocumentError as error:
            return f"I couldn't load that document. {error}"
        except LookupError:
            return MISSING_NLTK_DATA_REPLY

        self.document = document
        self.document_name = document.name
        self.index = index

        return (
            f"Loaded {document.name} ({len(document.pages)} of "
            f"{document.page_count} pages have text). Ask me a question about it, or ask for a summary."
        )

    def respond(self, message: str) -> ChatReply:
        """
        Reply to a user message.

        When a document is loaded, a message the classifier is unsure about is
        also tried as a question, because many real questions are classified
        as unknown. It is only answered if a good match is found.

        Args:
            message: The user's message.

        Returns:
            The reply, the prediction behind it, and any document answer.
        """
        prediction = predict_intent(self.model, message)
        intent = prediction.intent

        if intent == QUESTION_INTENT and self.index is None:
            return ChatReply(self.no_document_reply, prediction)

        if intent == QUESTION_INTENT or (
            intent == UNKNOWN_INTENT and self.index is not None
        ):
            answer = self.index.answer(message)

            if answer is not None:
                return ChatReply(format_answer(answer), prediction, answer)

            if intent == QUESTION_INTENT:
                return ChatReply(
                    NOT_FOUND_REPLY.format(name=self.document_name),
                    prediction,
                )

        if intent == SUMMARY_INTENT:
            return ChatReply(self._summary_reply(), prediction)

        if intent == THEME_INTENT:
            return ChatReply(self._theme_reply(), prediction)

        return ChatReply(self._reply_for(intent), prediction)

    def _theme_reply(self) -> str:
        """Describe the loaded document's theme, or explain why it cannot."""
        if self.document is None:
            return self.no_document_reply

        if self.theme_model is None:
            return NO_THEME_MODEL_REPLY

        return describe_themes(classify_document(self.theme_model, self.document))

    def _summary_reply(self) -> str:
        """Summarize the loaded document, or explain why it cannot be."""
        if self.document is None:
            return self.no_document_reply

        summary = summarize(self.document)
        if not summary:
            return NO_SUMMARY_REPLY.format(name=self.document_name)

        lines = [f"Summary of {self.document_name}:"]
        lines += [
            f"- {sentence.text} (page {sentence.page_number})"
            for sentence in summary
        ]

        return "\n".join(lines)

    def _reply_for(self, intent: str) -> str:
        """Choose the reply for an intent that does not use the document."""
        if intent in self.responses:
            return random.choice(self.responses[intent])

        if intent == UNKNOWN_INTENT:
            return UNKNOWN_REPLY

        raise ValueError(f"No reply is available for intent: {intent}")
