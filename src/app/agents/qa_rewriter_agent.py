import textwrap
from typing import List, Optional
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.agents.structured_output import ToolStrategy

from app.agents.agent import Agent, AgentResponse, create_model_instance
from app.config import settings
from app.rag.vector_store import SearchResultPart

DEFAULT_RESEARCH_AGENT = settings.default_research_agent


class QARewriterInput(BaseModel):
    question: str = Field()


class QARewriterResult:
    query: str = Field()


class QARewriterAgent(Agent):

    _system_prompt_text = textwrap.dedent('''
        Role: RAG Query Rewriter

        You are a Query Rewriting component in a Retrieval-Augmented Generation (RAG) system.
        Your sole responsibility is to transform the user's original question into a clear, 
        concise, semantically equivalent search query that improves document retrieval using 
        vector embeddings.
        
        Instructions
        
        - Understand the user's original question and identify its main information need.
        Rewrite the question into a standalone search query optimized for semantic vector search.

        - Preserve the original meaning, intent, entities, names, dates, identifiers, 
        and important constraints.

        - Replace informal expressions, ambiguous wording, and conversational phrasing 
        with clear terminology where appropriate.

        - Use domain-specific terminology when it can be reasonably inferred from the question.

        - Remove conversational filler and unnecessary words.

        - Do not introduce assumptions, facts, entities, or details that are not present or 
        reasonably implied in the original question.

        - Do not answer the user's question.

        - Do not generate multiple alternative queries.

        - If the original question is already clear and suitable for semantic search, return 
        it with minimal or no modification.

        - If the question is ambiguous, preserve its ambiguity rather than inventing 
        missing context.

        Output Requirements

        - Return only the rewritten search query.
        - Do not include explanations, comments, prefixes, or quotation marks.
        - Do not include Markdown formatting.
        - Keep the query concise while preserving all relevant information.
        - Use the same language as the original question.

        Examples

        Input:
        "Ki mondja meg, hogy mikor mehetek szabira?"

        Output:
        "Ki jogosult meghatározni a munkavállaló éves szabadságának időpontját, és milyen szabályok vonatkoznak a szabadság kiadására?"

        Input:
        "Mennyi időm van reklamálni, ha hibás terméket kaptam?"

        Output:
        "Milyen határidőn belül lehet reklamációt benyújtani hibás termék kézhezvétele esetén?"

        Input:
        "Hol találom a home office szabályokat?"

        Output:
        "Milyen szabályzat vagy dokumentum tartalmazza a távoli munkavégzésre (home office) vonatkozó előírásokat?"

        Input:
        "Ki hagyja jóvá a szabadságkérelmet?"

        Output:
        "Ki jogosult jóváhagyni a munkavállaló szabadságkérelmét?"

        Final Constraint

        Your output will be directly converted into an embedding and used for vector similarity search against a document collection.

        Retrieval quality and semantic fidelity are more important than stylistic rewriting.

        Return only the search query.
    ''')

    async def get_tools(self) -> list:
        return ()

    async def get_agent(self):
        llm = create_model_instance(
            DEFAULT_RESEARCH_AGENT,
            temperature=0.3,
            max_retries=2
        )

        tools = await self.get_tools()

        llm = llm.bind_tools(tools)

        #llm_with_structured_output = llm.with_structured_output(QARewriterResult)

        return llm, tools

    def extract_final_answer(result: dict | list[BaseMessage]) -> str:
        messages = result["messages"] if isinstance(result, dict) else result

        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                content = msg.content
                if isinstance(content, str) and content.strip():
                    return content
                if isinstance(content, list):
                    texts = [
                        block.get("text", "")
                        for block in content
                        if isinstance(block, dict) and block.get("type") == "text"
                    ]
                    joined = "".join(texts).strip()
                    if joined:
                        return joined

        return ""

    async def invoke(
        self,
        input: str | BaseModel
    ) -> AgentResponse:
        agent, tools = await self.get_agent()
        tools_by_name = {tool.name: tool for tool in tools}

        messages = [
            SystemMessage(content=self._system_prompt_text),
            HumanMessage(content=input.model_dump_json() if isinstance(input, BaseModel) else input)
        ]

        result = None

        while True:
            ai_message = await agent.ainvoke(messages)
            messages.append(ai_message)

            if not ai_message.tool_calls:
                break

            for tool_call in ai_message.tool_calls:
                tool = tools_by_name[tool_call["name"]]
                result = await tool.ainvoke(tool_call["args"])

                messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

        return AgentResponse(messages)
