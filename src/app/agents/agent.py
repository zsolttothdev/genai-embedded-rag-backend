from abc import ABC, abstractmethod
from dataclasses import dataclass, Field
from langchain.chat_models import init_chat_model
from langchain.chat_models import BaseChatModel
from langchain_core.outputs import LLMResult
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel
from typing import Any

from langchain_core.tools import Tool

from app.config import settings

DEFAULT_AGENT = settings.default_agent
DEFAULT_RESEARCH_AGENT = settings.default_research_agent

class Agent(ABC):

    @abstractmethod
    def get_tools(self) -> list[Tool]:
        ...
        
    @abstractmethod
    async def get_agent(self) -> BaseChatModel:
        ...
        
    @abstractmethod
    async def invoke(self, input: str | BaseModel) -> list[str]:
        ...
   
class AgentResponse():
    _messages: dict = None
    
    def __init__(self, messages: list[BaseMessage]):
        self._messages = messages
        
    def get_messages(self):
        return self._messages
    
    def get_last_message(self) -> str:
        for msg in reversed(self._messages):
            if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                content = msg.content

                if isinstance(content, str) and content.strip():
                    return content.strip()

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

def create_model_instance(
    model: str,
    temperature: float = 0.3,
    max_retries: int = 2
):
    if not model:
        raise ValueError("Model must be specified")
    
    if model.startswith("ollama"):
        llm = init_chat_model(
            model,
            base_url=settings.ollama_url,
            temperature=temperature,
            max_retries=max_retries,
            num_ctx=settings.ollama_num_ctx,
        )
    else:
        llm = init_chat_model(
            model,
            temperature=temperature,
            max_retries=max_retries
        )
    
    return llm