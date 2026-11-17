from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nlp_classifier import app, document_classifier, intent_classifier
from nlp_classifier import chatbot as chatbot_module
from nlp_classifier.app import (
    APP_HELP_TEXT,
    NO_DOCUMENT_TEXT,
    NO_THEME_MODEL_TEXT,
    Message,
    Session,
    clear_document,
    describe_document,
    load_models,
    load_upload,
    new_chatbot,
    send_message,
)
from nlp_classifier.chatbot import load_responses
from nlp_classifier.document_classifier import ThemePrediction
from test_document_processor import write_pdf
from test_intent_classifier import LABELS, TEXTS


APP_PATH = str(Path(app.__file__))


@pytest.fixture(scope="module")
def intent_model():
    return intent_classifier.train_model(TEXTS, LABELS)


@pytest.fixture
def session(intent_model):
    return Session(new_chatbot(intent_model, None))


def pdf_bytes(tmp_path, pages):
    """Create PDF bytes from pages of text lines."""
    return write_pdf(tmp_path / "source.pdf", pages).read_bytes()


# load_models


def test_load_models_returns_none_for_missing_models(monkeypatch):
    def missing():
        raise FileNotFoundError

    monkeypatch.setattr(intent_classifier, "load_model", missing)
    monkeypatch.setattr(document_classifier, "load_model", missing)

    assert load_models() == (None, None)


# load_upload and describe_document


def test_load_upload_loads_document_under_its_own_name(session, tmp_path):
    data = pdf_bytes(tmp_path, [["The first page has text."], [], ["The third page."]])

    assert load_upload(session, "Report.pdf", data) is True

    assert session.chatbot.document.name == "Report.pdf"
    assert session.document.name == "Report.pdf"
    assert session.document.pages_text == "2 of 3 pages have text"
    assert session.document.theme_text == NO_THEME_MODEL_TEXT
    assert session.messages[-1].text.startswith("Loaded Report.pdf")


def test_load_upload_reports_unreadable_file_and_keeps_previous_document(session, tmp_path):
    load_upload(session, "Report.pdf", pdf_bytes(tmp_path, [["Some text here."]]))

    assert load_upload(session, "broken.pdf", b"this is not a pdf") is False

    assert session.document.name == "Report.pdf"
    assert session.messages[-1].text.startswith("I couldn't load that document.")


def test_load_upload_uses_only_the_file_name(session, tmp_path):
    data = pdf_bytes(tmp_path, [["Some text here."]])

    assert load_upload(session, "../../outside/Report.pdf", data) is True
    assert session.document.name == "Report.pdf"


def test_describe_document_shows_theme_percentage(session, tmp_path, monkeypatch):
    load_upload(session, "Report.pdf", pdf_bytes(tmp_path, [["Some text here."]]))
    session.chatbot.theme_model = "model"
    monkeypatch.setattr(
        document_classifier,
        "classify_document",
        lambda model, document: [ThemePrediction("Business", 0.923), ThemePrediction("World", 0.077)],
    )

    assert describe_document(session.chatbot).theme_text == "Theme: Business (92%)"


# send_message and clear_document


def test_send_message_adds_message_reply_and_details(session):
    send_message(session, "  hello there  ")

    user, reply = session.messages
    assert user == Message("user", "hello there")
    assert reply.role == "assistant"
    assert reply.text in load_responses()["greeting"]
    assert reply.details.startswith("greeting, confidence")


def test_send_message_ignores_blank_messages(session):
    send_message(session, "   ")

    assert session.messages == []


@pytest.mark.parametrize("command", ["help", "HELP", " Help "])
def test_send_message_answers_help_command(session, command):
    send_message(session, command)

    assert session.messages[-1] == Message("assistant", APP_HELP_TEXT)


def test_clear_document_removes_document_and_conversation(session, tmp_path):
    load_upload(session, "Report.pdf", pdf_bytes(tmp_path, [["Some text here."]]))
    session.upload_id = "file-1"
    send_message(session, "hello")
    old_chatbot = session.chatbot

    clear_document(session)

    assert session.messages == []
    assert session.document is None
    assert session.upload_id is None
    assert session.uploader_key == 1
    assert session.chatbot is not old_chatbot
    assert session.chatbot.document is None
    assert session.chatbot.model is old_chatbot.model
    assert session.chatbot.no_document_reply == NO_DOCUMENT_TEXT


# The interface, run without a browser


def use_models(monkeypatch, intent_model=None, theme_model=None):
    """
    Make the app load the given models instead of the trained ones on disk.

    AppTest runs app.py as a fresh script, so its own functions cannot be
    replaced. The model loaders in the shared modules are replaced instead.
    """
    def loader(model):
        def load():
            if model is None:
                raise FileNotFoundError
            return model
        return load

    st.cache_resource.clear()
    monkeypatch.setattr(intent_classifier, "load_model", loader(intent_model))
    monkeypatch.setattr(document_classifier, "load_model", loader(theme_model))


@pytest.fixture
def interface(monkeypatch, intent_model):
    """Run the app with a small intent model and no theme model."""
    use_models(monkeypatch, intent_model)
    yield
    st.cache_resource.clear()


def test_interface_shows_title_upload_and_chat_box(interface):
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()

    assert not at.exception
    assert at.title[0].value == "NLP_Classifier"
    assert at.sidebar.header[0].value == "Document"
    assert at.chat_input[0].placeholder == "Ask about your document..."


def test_interface_replies_to_messages(interface):
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()

    at.chat_input[0].set_value("hello there").run()

    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert at.chat_message[1].markdown[0].value in load_responses()["greeting"]


def test_interface_uses_the_provided_model_not_the_one_on_disk(monkeypatch, intent_model):
    use_models(monkeypatch, intent_model)
    loaded = []
    original = intent_classifier.load_model
    monkeypatch.setattr(intent_classifier, "load_model", lambda: loaded.append(1) or original())

    AppTest.from_file(APP_PATH, default_timeout=60).run()

    assert loaded == [1]
    st.cache_resource.clear()


def test_interface_shows_debug_details_only_when_checked(interface):
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.chat_input[0].set_value("hello there").run()

    assert not [c for c in at.main.caption if c.value.startswith("Debug:")]

    at.sidebar.checkbox[0].check().run()

    assert any(c.value.startswith("Debug: greeting") for c in at.main.caption)


def test_interface_asks_for_document_before_answering_questions(interface, monkeypatch):
    monkeypatch.setattr(
        chatbot_module,
        "predict_intent",
        lambda model, text: intent_classifier.IntentPrediction(
            "ask_document_question", 0.9, "ask_document_question"
        ),
    )
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()

    at.chat_input[0].set_value("What was the revenue?").run()

    assert at.chat_message[1].markdown[0].value == NO_DOCUMENT_TEXT


def test_interface_clear_document_empties_conversation(interface):
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.chat_input[0].set_value("hello there").run()

    at.sidebar.button[0].click().run()

    assert len(at.chat_message) == 0


def test_interface_explains_missing_intent_model(monkeypatch):
    use_models(monkeypatch)

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()

    assert "No trained intent classifier" in at.error[0].value
    assert len(at.chat_input) == 0
    st.cache_resource.clear()
