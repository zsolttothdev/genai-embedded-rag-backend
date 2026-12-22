from unittest.mock import AsyncMock, MagicMock
import pytest
from langchain_core.messages import AIMessage

from app.agents.agent import AgentResponse
from app.workflows.document_research.workflow import NO_ANSWER_TEXT, build_graph
from app.rag.vector_store import Metadata, SearchResult, SearchResultPart


def _make_match(
    *,
    doc_id: str = "policy.pdf",
    chunk_id: str = "c-1",
    text: str = "Szabadság szabályzat",
    score: float = 0.85,
) -> SearchResultPart:
    return SearchResultPart(
        doc_id=doc_id,
        chunk_id=chunk_id,
        text=text,
        score=score,
        metadata=Metadata(source=doc_id, page=1, chunk=0),
    )


def _make_deps():
    retriever = MagicMock()
    retriever.search = AsyncMock()

    qa_rewriter = MagicMock()
    qa_rewriter.invoke = AsyncMock(
        return_value=AgentResponse([AIMessage(content="átírt kérdés")])
    )

    research_agent = MagicMock()
    research_agent.invoke = AsyncMock(
        return_value=AgentResponse(
            [AIMessage(content="A válasz [policy.pdf, p. 1, 1].")]
        )
    )

    return retriever, qa_rewriter, research_agent


class TestDocumentResearchWorkflow:

    @pytest.mark.asyncio
    async def test_happy_path_filters_by_min_score_and_generates_answer(self):
        retriever, qa_rewriter, research_agent = _make_deps()
        keep = _make_match(chunk_id="keep", score=0.75)
        drop = _make_match(chunk_id="drop", score=0.10)

        retriever.search.return_value = SearchResult(
            query="eredeti kérdés",
            count=2,
            matches=[keep, drop],
        )

        graph = build_graph(
            retriever=retriever,
            qa_rewriter_agent=qa_rewriter,
            research_agent=research_agent,
            top_k=4,
            min_score=0.3,
        )

        result = await graph.ainvoke({"question": "Mennyi szabadság jár?"})

        qa_rewriter.invoke.assert_awaited_once_with("Mennyi szabadság jár?")
        retriever.search.assert_awaited_once_with(
            "átírt kérdés",
            top_k=4,
            max_chars=500,
        )

        research_agent.invoke.assert_awaited_once()
        research_input = research_agent.invoke.call_args.args[0]
        assert research_input.question == "átírt kérdés"
        assert research_input.sources == [
            {
                "doc_id": "policy.pdf",
                "chunk_id": "keep",
                "text": "Szabadság szabályzat",
                "score": 0.75,
                "metadata": {"source": "policy.pdf", "page": 1, "chunk": 0},
            }
        ]

        assert result["answer"] == "A válasz [policy.pdf, p. 1, 1]."
        assert result["has_answer"] is True
        assert result["sources"] == [keep]

    @pytest.mark.asyncio
    async def test_no_relevant_matches_routes_to_no_answer_and_skips_research(self):
        retriever, qa_rewriter, research_agent = _make_deps()
        retriever.search.return_value = SearchResult(
            query="q",
            count=1,
            matches=[_make_match(score=0.29)],
        )

        graph = build_graph(
            retriever=retriever,
            qa_rewriter_agent=qa_rewriter,
            research_agent=research_agent,
            min_score=0.3,
        )

        result = await graph.ainvoke({"question": "Ismeretlen téma"})

        research_agent.invoke.assert_not_awaited()
        assert result["answer"] == NO_ANSWER_TEXT
        assert result["has_answer"] is False
        assert result["sources"] == []

    @pytest.mark.asyncio
    async def test_empty_matches_routes_to_no_answer(self):
        retriever, qa_rewriter, research_agent = _make_deps()
        retriever.search.return_value = SearchResult(
            query="q",
            count=0,
            matches=[],
        )

        graph = build_graph(
            retriever=retriever,
            qa_rewriter_agent=qa_rewriter,
            research_agent=research_agent,
        )

        result = await graph.ainvoke({"question": "Üres találat"})

        research_agent.invoke.assert_not_awaited()
        assert result["has_answer"] is False
        assert result["answer"] == NO_ANSWER_TEXT
        assert result["sources"] == []

    @pytest.mark.asyncio
    async def test_rewriter_exception_falls_back_and_still_retrieves(self):
        retriever, qa_rewriter, research_agent = _make_deps()
        qa_rewriter.invoke.side_effect = RuntimeError("Rewriter timeout")
        match = _make_match(score=0.9)
        retriever.search.return_value = SearchResult(
            query="q",
            count=1,
            matches=[match],
        )

        graph = build_graph(
            retriever=retriever,
            qa_rewriter_agent=qa_rewriter,
            research_agent=research_agent,
        )

        result = await graph.ainvoke({"question": "Fallback kérdés"})

        retriever.search.assert_awaited_once_with(
            "Fallback kérdés",
            top_k=5,
            max_chars=500,
        )
        research_agent.invoke.assert_awaited_once()
        assert result["has_answer"] is True

    @pytest.mark.asyncio
    async def test_exact_min_score_boundary_is_included(self):
        retriever, qa_rewriter, research_agent = _make_deps()
        boundary = _make_match(score=0.3)
        retriever.search.return_value = SearchResult(
            query="q",
            count=1,
            matches=[boundary],
        )

        graph = build_graph(
            retriever=retriever,
            qa_rewriter_agent=qa_rewriter,
            research_agent=research_agent,
            min_score=0.3,
        )

        result = await graph.ainvoke({"question": "Határérték"})

        assert result["has_answer"] is True
        assert result["sources"] == [boundary]

    @pytest.mark.asyncio
    async def test_blank_rewriter_response_falls_back_to_original_question(self):
        retriever, qa_rewriter, research_agent = _make_deps()
        qa_rewriter.invoke.return_value = AgentResponse([AIMessage(content="   ")])
        match = _make_match(score=0.9)
        retriever.search.return_value = SearchResult(
            query="q",
            count=1,
            matches=[match],
        )

        graph = build_graph(
            retriever=retriever,
            qa_rewriter_agent=qa_rewriter,
            research_agent=research_agent,
        )

        result = await graph.ainvoke({"question": "Eredeti kérdés"})

        retriever.search.assert_awaited_once_with(
            "Eredeti kérdés",
            top_k=5,
            max_chars=500,
        )
        assert result["has_answer"] is True

    @pytest.mark.asyncio
    async def test_research_agent_error_propagates(self):
        retriever, qa_rewriter, research_agent = _make_deps()
        retriever.search.return_value = SearchResult(
            query="q",
            count=1,
            matches=[_make_match(score=0.9)],
        )
        research_agent.invoke.side_effect = RuntimeError("LLM timeout")

        graph = build_graph(
            retriever=retriever,
            qa_rewriter_agent=qa_rewriter,
            research_agent=research_agent,
        )

        with pytest.raises(RuntimeError, match="LLM timeout"):
            await graph.ainvoke({"question": "Mennyi szabadság jár?"})