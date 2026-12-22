import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agents.agent import AgentResponse
from app.agents.qa_rewriter_agent import QARewriterAgent, QARewriterInput


class TestQARewriterAgent:

    @pytest.mark.asyncio
    async def test_get_tools_is_empty(self):
        agent = QARewriterAgent()
        assert await agent.get_tools() == ()

    @pytest.mark.asyncio
    async def test_get_agent_calls_model_factory_and_bind_tools(self):
        agent = QARewriterAgent()
        bound_llm = MagicMock()

        base_llm = MagicMock()
        base_llm.bind_tools.return_value = bound_llm

        with patch(
            "app.agents.qa_rewriter_agent.create_model_instance",
            return_value=base_llm,
        ) as create_model_mock:
            llm, tools = await agent.get_agent()

        create_model_mock.assert_called_once()
        base_llm.bind_tools.assert_called_once_with(())
        assert llm is bound_llm
        assert tools == ()

    @pytest.mark.asyncio
    async def test_invoke_current_implementation_fails_on_non_iterable_tools(self):
        """
        A jelenlegi QARewriterAgent.get_agent() (llm, llm_with_structured_output) tuple-t ad,
        ezért az invoke() tools_by_name építésekor TypeError-t dob.
        """
        agent = QARewriterAgent()
        base_llm = MagicMock()
        base_llm.bind_tools.return_value = base_llm
        base_llm.with_structured_output.return_value = MagicMock()

        with patch(
            "app.agents.qa_rewriter_agent.create_model_instance",
            return_value=base_llm,
        ):
            with pytest.raises(TypeError):
                await agent.invoke("Ki hagyja jóvá a szabadságkérelmet?")

    @pytest.mark.asyncio
    async def test_invoke_rewrites_query_when_tools_returned_from_factory_patch(self):
        """
        Ha a get_agent() (llm, tools) formátumra van javítva (vagy a tesztben a tools iterálható),
        a teljes invoke() lefut valódi LLM API nélkül.
        """
        agent = QARewriterAgent()
        bound_llm = MagicMock()
        bound_llm.ainvoke = AsyncMock(
            return_value=AIMessage(
                content="Ki jogosult jóváhagyni a munkavállaló szabadságkérelmét?"
            )
        )
        base_llm = MagicMock()
        base_llm.bind_tools.return_value = bound_llm
        base_llm.with_structured_output.return_value = MagicMock()

        fake_tool = MagicMock()
        fake_tool.name = "noop"

        with (
            patch(
                "app.agents.qa_rewriter_agent.create_model_instance",
                return_value=base_llm,
            ),
            patch.object(agent, "get_tools", new=AsyncMock(return_value=[fake_tool])),
            patch.object(
                agent,
                "get_agent",
                new=AsyncMock(return_value=(bound_llm, [])),
            ),
        ):
            response = await agent.invoke(
                QARewriterInput(question="Ki hagyja jóvá a szabadságkérelmet?")
            )

        assert isinstance(response, AgentResponse)
        assert (
            response.get_last_message()
            == "Ki jogosult jóváhagyni a munkavállaló szabadságkérelmét?"
        )
        sent_messages = bound_llm.ainvoke.call_args.args[0]
        assert isinstance(sent_messages[0], SystemMessage)
        assert isinstance(sent_messages[1], HumanMessage)
        parsed = json.loads(sent_messages[1].content)
        assert parsed["question"] == "Ki hagyja jóvá a szabadságkérelmet?"