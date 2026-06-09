"""Simple RAG Agent package.

Provides a minimal agent that decides whether to query the knowledge base
and returns grounded answers with citations.
"""

from src.agent.simple_rag_agent import (
    AgentResponse,
    SimpleRagAgent,
    is_knowledge_query,
)

__all__ = [
    "AgentResponse",
    "SimpleRagAgent",
    "is_knowledge_query",
]
