"""Streamlit interface for the chatbot.

Start it with:

    uv run streamlit run src/nlp_classifier/app.py

The interface reuses the Chatbot class, so it answers questions, summarizes,
and identifies themes the same way as the command-line chatbot.
"""

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.pipeline import Pipeline

from nlp_classifier import document_classifier, intent_classifier
from nlp_classifier.chatbot import Chatbot, load_responses, reply_details
from nlp_classifier.main import HELP_COMMAND, TRAINING_COMMAND


PAGE_TITLE = "NLP_Classifier"
CHAT_PLACEHOLDER = "Ask about your document..."
NO_THEME_MODEL_TEXT = "Theme: model not trained"

NO_DOCUMENT_TEXT = "Upload a PDF in the sidebar first, then ask me about it."
APP_HELP_TEXT = (
    "Upload a PDF in the sidebar, then ask me questions about it, ask for a "
    "summary, or ask what it is about. Clear Document removes the document "
    "and this conversation."
)


@dataclass
class Message:
    """
    One message in the conversation.

    Attributes:
        role: "user" or "assistant".
        text: The message, in Markdown.
        details: How the reply was chosen, shown when debugging is on.
    """

    role: str
    text: str
    details: str | None = None


@dataclass
class DocumentInfo:
    """What the sidebar shows about the loaded document."""

    name: str
    pages_text: str
    theme_text: str


@dataclass
class Session:
    """
    Everything one browser tab keeps between interactions.

    Attributes:
        chatbot: The chatbot for this tab.
        messages: The conversation so far.
        document: The loaded document's details, if one is loaded.
        upload_id: Identifies the uploaded file that was last processed, so
            it is not processed again each time the page updates.
        uploader_key: Changing this empties the file uploader.
    """

    chatbot: Chatbot
    messages: list[Message] = field(default_factory=list)
    document: DocumentInfo | None = None
    upload_id: str | None = None
    uploader_key: int = 0


def new_chatbot(intent_model: Pipeline, theme_model: Pipeline | None) -> Chatbot:
    """Create a chatbot with replies worded for this interface."""
    return Chatbot(intent_model, load_responses(), theme_model, NO_DOCUMENT_TEXT)


def load_models() -> tuple[Pipeline | None, Pipeline | None]:
    """
    Load the intent and theme classifiers.

    Returns:
        The intent model and the theme model, each None if not trained.
    """
    try:
        intent_model = intent_classifier.load_model()
    except FileNotFoundError:
        intent_model = None

    try:
        theme_model = document_classifier.load_model()
    except FileNotFoundError:
        theme_model = None

    return intent_model, theme_model


def describe_document(chatbot: Chatbot) -> DocumentInfo:
    """
    Describe the chatbot's loaded document for the sidebar.

    Args:
        chatbot: A chatbot with a document loaded.

    Returns:
        The document's name, page counts, and most likely theme.
    """
    document = chatbot.document
    pages_text = f"{len(document.pages)} of {document.page_count} pages have text"

    if chatbot.theme_model is None:
        theme_text = NO_THEME_MODEL_TEXT
    else:
        top = document_classifier.classify_document(chatbot.theme_model, document)[0]
        theme_text = f"Theme: {top.theme} ({top.probability:.0%})"

    return DocumentInfo(document.name, pages_text, theme_text)


def load_upload(session: Session, file_name: str, data: bytes) -> bool:
    """
    Load an uploaded PDF into the chatbot.

    The file is saved to a temporary folder under its own name, so the
    chatbot reports the right name, and the folder is deleted afterward.

    Args:
        session: The current session.
        file_name: The uploaded file's name.
        data: The uploaded file's contents.

    Returns:
        Whether the document was loaded. Either way, the chatbot's message
        is added to the conversation.
    """
    previous = session.chatbot.document

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / Path(file_name).name
        path.write_bytes(data)
        message = session.chatbot.load_document(path)

    session.messages.append(Message("assistant", message))

    loaded = session.chatbot.document is not previous
    if loaded:
        session.document = describe_document(session.chatbot)

    return loaded


def send_message(session: Session, text: str) -> None:
    """
    Add a user message and the chatbot's reply to the conversation.

    Args:
        session: The current session.
        text: The user's message.
    """
    text = text.strip()
    if not text:
        return

    session.messages.append(Message("user", text))

    if text.lower() == HELP_COMMAND:
        session.messages.append(Message("assistant", APP_HELP_TEXT))
        return

    reply = session.chatbot.respond(text)
    session.messages.append(Message("assistant", reply.text, reply_details(reply)))


def clear_document(session: Session) -> None:
    """
    Remove the loaded document and the conversation.

    Args:
        session: The current session. Its chatbot is replaced with a new one
            that has no document loaded.
    """
    old = session.chatbot
    session.chatbot = new_chatbot(old.model, old.theme_model)
    session.messages.clear()
    session.document = None
    session.upload_id = None
    session.uploader_key += 1


def main() -> None:
    """Draw the interface and respond to the user."""
    import streamlit as st

    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    st.title(PAGE_TITLE)

    models = st.cache_resource(load_models)()
    intent_model, theme_model = models

    if intent_model is None:
        st.error(
            "No trained intent classifier was found. Train one first with: "
            f"`{TRAINING_COMMAND}`"
        )
        st.stop()

    if "session" not in st.session_state:
        st.session_state.session = Session(new_chatbot(intent_model, theme_model))
    session: Session = st.session_state.session

    with st.sidebar:
        st.header("Document")
        upload = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            key=f"uploader_{session.uploader_key}",
        )

        if upload is not None and upload.file_id != session.upload_id:
            session.upload_id = upload.file_id
            with st.spinner("Reading the PDF..."):
                load_upload(session, upload.name, upload.getvalue())

        if session.document is not None:
            st.markdown(f"**{session.document.name}**")
            st.caption(session.document.pages_text)
            st.caption(session.document.theme_text)

        st.divider()
        st.header("Options")
        show_debug = st.checkbox("Show debug panel")

        if st.button("Clear Document"):
            clear_document(session)
            st.rerun()

    prompt = st.chat_input(CHAT_PLACEHOLDER)
    if prompt:
        with st.spinner("Thinking..."):
            send_message(session, prompt)

    for message in session.messages:
        with st.chat_message(message.role):
            st.markdown(message.text)
            if show_debug and message.details:
                st.caption(f"Debug: {message.details}")


if __name__ == "__main__":
    main()
