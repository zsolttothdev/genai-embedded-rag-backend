import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agents.agent import AgentResponse
from app.agents.document_research_agent import (
    DocumentResearchAgent,
    DocumentResearchInput,
)


def _make_model_mocks(side_effects: list[AIMessage]):
    bound_llm = MagicMock()
    bound_llm.ainvoke = AsyncMock(side_effect=side_effects)

    base_llm = MagicMock()
    base_llm.bind_tools.return_value = bound_llm
    return base_llm, bound_llm


class TestDocumentResearchAgent:

    @pytest.mark.asyncio
    async def test_get_tools_is_empty(self):
        agent = DocumentResearchAgent()
        assert await agent.get_tools() == ()

    @pytest.mark.asyncio
    async def test_get_agent_creates_model_and_binds_tools(self):
        agent = DocumentResearchAgent()
        fake_tool = MagicMock()
        fake_tool.name = "policy_lookup"
        base_llm, bound_llm = _make_model_mocks([])

        with (
            patch(
                "app.agents.document_research_agent.create_model_instance",
                return_value=base_llm,
            ) as create_model_mock,
            patch.object(agent, "get_tools", new=AsyncMock(return_value=[fake_tool])),
        ):
            llm, tools = await agent.get_agent()

        assert llm is bound_llm
        assert tools == [fake_tool]
        create_model_mock.assert_called_once()
        base_llm.bind_tools.assert_called_once_with([fake_tool])

    @pytest.mark.asyncio
    async def test_invoke_with_string_input_sends_system_and_human_messages(self):
        agent = DocumentResearchAgent()
        base_llm, bound_llm = _make_model_mocks([
            AIMessage(content="A szabadság 20 nap [hr.pdf, p. 1, 1].")
        ])

        with patch(
            "app.agents.document_research_agent.create_model_instance",
            return_value=base_llm,
        ):
            response = await agent.invoke("Mennyi a szabadság?")

        assert isinstance(response, AgentResponse)
        assert response.get_last_message() == "A szabadság 20 nap [hr.pdf, p. 1, 1]."

        sent_messages = bound_llm.ainvoke.call_args.args[0]
        assert isinstance(sent_messages[0], SystemMessage)
        assert "internal policy search assistant" in sent_messages[0].content
        assert isinstance(sent_messages[1], HumanMessage)
        assert sent_messages[1].content == "Mennyi a szabadság?"

    @pytest.mark.asyncio
    async def test_invoke_with_pydantic_input_serializes_json(self):
        agent = DocumentResearchAgent()
        base_llm, bound_llm = _make_model_mocks([
            AIMessage(content="A jóváhagyó a HR vezető [policy.pdf, p. 2, 1].")
        ])

        payload = DocumentResearchInput(
            question="Ki hagyja jóvá?",
            sources=[
                {
                    "doc_id": "policy.pdf",
                    "chunk_id": "c1",
                    "text": "Részlet",
                    "score": 0.9,
                    "metadata": {"source": "policy.pdf", "page": 1, "chunk": 0},
                }
            ],
        )

        with patch(
            "app.agents.document_research_agent.create_model_instance",
            return_value=base_llm,
        ):
            response = await agent.invoke(payload)

        assert response.get_last_message().startswith("A jóváhagyó")
        sent_messages = bound_llm.ainvoke.call_args.args[0]
        parsed = json.loads(sent_messages[1].content)
        assert parsed["question"] == "Ki hagyja jóvá?"
        assert parsed["sources"][0]["chunk_id"] == "c1"

    @pytest.mark.asyncio
    async def test_invoke_executes_tool_calls_loop(self):
        agent = DocumentResearchAgent()

        fake_tool = MagicMock()
        fake_tool.name = "search_policy"
        fake_tool.ainvoke = AsyncMock(return_value="25 nap alap")

        base_llm, bound_llm = _make_model_mocks([
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc-1",
                        "name": "search_policy",
                        "args": {"query": "szabadság"},
                    }
                ],
            ),
            AIMessage(content="25 nap [policy.pdf, p. 3, 2]."),
        ])

        with (
            patch(
                "app.agents.document_research_agent.create_model_instance",
                return_value=base_llm,
            ),
            patch.object(agent, "get_tools", new=AsyncMock(return_value=[fake_tool])),
        ):
            response = await agent.invoke("Hány nap szabadság jár?")

        fake_tool.ainvoke.assert_awaited_once_with({"query": "szabadság"})
        assert response.get_last_message() == "25 nap [policy.pdf, p. 3, 2]."

        tool_msgs = [m for m in response.get_messages() if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].tool_call_id == "tc-1"
        assert tool_msgs[0].content == "25 nap alap"