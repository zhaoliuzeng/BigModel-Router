from unittest.mock import MagicMock
from src.adapters.langchain_adapter import _to_langchain_messages, _aimessage_to_openai_response


def test_to_langchain_messages_pure_text():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]
    result = _to_langchain_messages(messages)
    assert len(result) == 3
    assert result[0].content == "You are helpful."
    assert result[0].type == "system"
    assert result[1].content == "Hello"
    assert result[1].type == "human"
    assert result[2].content == "Hi!"
    assert result[2].type == "ai"


def test_to_langchain_messages_multimodal():
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "Describe this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ]}
    ]
    result = _to_langchain_messages(messages)
    assert len(result) == 1
    assert result[0].type == "human"
    assert isinstance(result[0].content, list)
    assert result[0].content[0]["type"] == "text"


def test_to_langchain_messages_default_role():
    messages = [
        {"role": "unknown", "content": "Test"}
    ]
    result = _to_langchain_messages(messages)
    assert result[0].type == "human"


def test_aimessage_to_openai_response():
    mock_msg = MagicMock()
    mock_msg.id = "chatcmpl-123"
    mock_msg.content = "Hello from AI"
    mock_msg.response_metadata = {"finish_reason": "stop"}

    response = _aimessage_to_openai_response(mock_msg, "test-model")
    assert response["id"] == "chatcmpl-123"
    assert response["object"] == "chat.completion"
    assert response["model"] == "test-model"
    assert response["choices"][0]["message"]["content"] == "Hello from AI"
    assert response["choices"][0]["message"]["role"] == "assistant"
    assert response["choices"][0]["finish_reason"] == "stop"


def test_aimessage_to_openai_response_without_id():
    mock_msg = MagicMock()
    mock_msg.id = None
    mock_msg.content = "Response"
    mock_msg.response_metadata = {}

    response = _aimessage_to_openai_response(mock_msg, "m")
    assert response["id"] == "chatcmpl-unknown"
    assert response["choices"][0]["finish_reason"] == "stop"
