from unittest.mock import MagicMock, patch
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.agent import AgentResponse, create_model_instance


class TestAgentResponse:

    def test_get_messages_returns_original_list(self):
        msgs = [HumanMessage(content="Hello"), AIMessage(content="Hi!")]
        response = AgentResponse(msgs)

        assert response.get_messages() == msgs

    def test_get_last_message_returns_plain_string(self):
        response = AgentResponse([
            HumanMessage(content="Question"),
            AIMessage(content="  First reply  "),
            AIMessage(content="  Final reply  "),
        ])

        assert response.get_last_message() == "Final reply"

    def test_get_last_message_skips_tool_call_messages(self):
        response = AgentResponse([
            HumanMessage(content="Question"),
            AIMessage(content="Usable reply"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call-1", "name": "lookup", "args": {}}],
            ),
            ToolMessage(content="result", tool_call_id="call-1"),
        ])

        assert response.get_last_message() == "Usable reply"

    def test_get_last_message_handles_content_blocks(self):
        response = AgentResponse([
            AIMessage(
                content=[
                    {"type": "text", "text": "Part one. "},
                    {"type": "reasoning", "text": "internal thought"},
                    {"type": "text", "text": "Part two."},
                ]
            )
        ])

        assert response.get_last_message() == "Part one. Part two."

    def test_get_last_message_returns_empty_when_no_ai_text(self):
        response = AgentResponse([
            HumanMessage(content="Question only"),
            AIMessage(content="   "),
        ])

        assert response.get_last_message() == ""


class TestCreateModelInstance:

    def test_raises_on_empty_model(self):
        with pytest.raises(ValueError, match="Model must be specified"):
            create_model_instance("")

    def test_creates_non_ollama_model(self):
        fake_llm = MagicMock()
        with patch("app.agents.agent.init_chat_model", return_value=fake_llm) as init_mock:
            llm = create_model_instance("openai:gpt-4o-mini", temperature=0.1, max_retries=1)

        assert llm is fake_llm
        init_mock.assert_called_once_with(
            "openai:gpt-4o-mini",
            temperature=0.1,
            max_retries=1,
        )

    def test_creates_ollama_model_with_env_defaults(self, monkeypatch):
        monkeypatch.setattr(
            "app.agents.agent.settings.ollama_url", "http://localhost:11434"
        )
        monkeypatch.setattr("app.agents.agent.settings.ollama_num_ctx", 4096)
        fake_llm = MagicMock()

        with patch("app.agents.agent.init_chat_model", return_value=fake_llm) as init_mock:
            llm = create_model_instance("ollama:qwen2.5", temperature=0.2, max_retries=3)

        assert llm is fake_llm
        init_mock.assert_called_once_with(
            "ollama:qwen2.5",
            base_url="http://localhost:11434",
            temperature=0.2,
            max_retries=3,
            num_ctx=4096,
        )