"""
Base agent class and interface.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import uuid
from datetime import datetime


class AgentRequest:
    """Request object sent to an agent."""

    def __init__(
        self,
        task_id: str,
        user_id: str,
        prompt: str,
        context_embeddings: Optional[List[float]] = None,
        max_tokens: int = 500,
        timeout_s: int = 30
    ):
        self.task_id = task_id
        self.user_id = user_id
        self.prompt = prompt
        self.context_embeddings = context_embeddings
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "user_id": self.user_id,
            "prompt": self.prompt,
            "context_embeddings": self.context_embeddings,
            "max_tokens": self.max_tokens,
            "timeout_s": self.timeout_s
        }


class AgentResponse:
    """Response object returned from an agent."""

    def __init__(
        self,
        task_id: str,
        agent_id: str,
        result_text: str,
        confidence_score: float,
        evidence: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.task_id = task_id
        self.agent_id = agent_id
        self.result_text = result_text
        self.confidence_score = confidence_score
        self.evidence = evidence or []
        self.metadata = metadata or {}
        self.timestamp = datetime.utcnow().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "result_text": self.result_text,
            "confidence_score": self.confidence_score,
            "evidence": self.evidence,
            "metadata": self.metadata,
            "timestamp": self.timestamp
        }


class Agent(ABC):
    """Abstract base class for all agents."""

    def __init__(self, agent_id: str, name: str):
        self.agent_id = agent_id
        self.name = name

    @abstractmethod
    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute the agent's task."""
        pass

    def _generate_response(
        self,
        task_id: str,
        result_text: str,
        confidence_score: float,
        evidence: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> AgentResponse:
        """Helper to create a response."""
        return AgentResponse(
            task_id=task_id,
            agent_id=self.agent_id,
            result_text=result_text,
            confidence_score=confidence_score,
            evidence=evidence,
            metadata=metadata
        )
