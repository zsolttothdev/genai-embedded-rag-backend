import dataclasses

from app.agents.agent import Agent
from app.agents.document_research_agent import DocumentResearchInput
from app.config import settings
from app.rag.vector_store import VectorStore, SearchResultPart
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class Source(TypedDict):
    doc_id: str
    chunk_id: str
    snippet: str
    score: float

class RagState(TypedDict, total=False):
    question: str
    sources: list[SearchResultPart]
    answer: str
    has_answer: bool

NO_ANSWER_TEXT = "A rendelkezésre álló dokumentumok alapján erre nem tudok válaszolni."

def build_graph(
    retriever: VectorStore, 
    qa_rewriter_agent: Agent, 
    research_agent: Agent, 
    top_k: int = settings.rag_top_k, 
    min_score: float = settings.rag_min_score
):
    
    async def rewrite_query(state: RagState) -> dict:
        question = state["question"]

        try:
            response = await qa_rewriter_agent.invoke(question)
            
            search_query = response.get_last_message().strip() or question

        except Exception:
            search_query = question

        return {"question": search_query}
    
    async def retrieve(state: RagState) -> dict:
        hits = await retriever.search(
            state["question"], 
            top_k=top_k, 
            max_chars=500
        )
        
        relevant = [h for h in hits.matches if h.score >= min_score]
        return {"sources": relevant}

    async def route(state: RagState) -> str:
        return "generate" if state["sources"] else "no_answer"

    async def generate(state: RagState) -> dict:
        response = await research_agent.invoke(
            DocumentResearchInput(
                question=state["question"],
                sources=[dataclasses.asdict(h) for h in state["sources"]],
            )
        )
        
        return  {"answer": response.get_last_message(), "has_answer": True}

    def no_answer(state: RagState) -> dict:
        return {"answer": NO_ANSWER_TEXT, "has_answer": False, "sources": []}

    g = StateGraph(RagState)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("no_answer", no_answer)

    g.add_edge(START, "rewrite_query")
    g.add_edge("rewrite_query", "retrieve")
    
    g.add_conditional_edges(
        "retrieve", 
        route, 
        {
            "generate": "generate", 
            "no_answer": "no_answer"
        }
    )
    
    g.add_edge("generate", END)
    g.add_edge("no_answer", END)
    return g.compile()
