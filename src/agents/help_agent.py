"""
HelpAgent: Requests input from human experts via Streamlit UI.
"""

from typing import Dict, Any, Optional
from .base import Agent, AgentRequest, AgentResponse
import uuid
from datetime import datetime


class HelpRequest:
    """Represents a help request to a human."""
    
    def __init__(self, task_id: str, user_id: str, prompt: str, context: str = ""):
        self.id = str(uuid.uuid4())
        self.task_id = task_id
        self.user_id = user_id
        self.prompt = prompt
        self.context = context
        self.created_at = datetime.utcnow().isoformat()
        self.responded = False
        self.response_text = None
        self.respondent_id = None
        self.responded_at = None


class HelpAgent(Agent):
    """Agent that requests human input to supplement AI responses."""

    def __init__(self):
        super().__init__(agent_id="help_agent", name="HelpAgent")
        self.pending_requests: Dict[str, HelpRequest] = {}
        self.completed_requests: Dict[str, HelpRequest] = {}

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Create a help request and return pending status."""
        try:
            help_req = HelpRequest(
                task_id=request.task_id,
                user_id=request.user_id,
                prompt=request.prompt
            )
            self.pending_requests[help_req.id] = help_req

            return self._generate_response(
                task_id=request.task_id,
                result_text=f"Help request created. Waiting for human response (ID: {help_req.id})",
                confidence_score=0.5,  # Pending until human responds
                metadata={
                    "source": "help_agent",
                    "request_id": help_req.id,
                    "status": "pending"
                }
            )

        except Exception as e:
            return self._generate_response(
                task_id=request.task_id,
                result_text=f"HelpAgent error: {str(e)}",
                confidence_score=0.0,
                metadata={"error": str(e)}
            )

    def submit_response(self, request_id: str, response_text: str, respondent_id: str) -> bool:
        """Submit a response to a help request."""
        if request_id not in self.pending_requests:
            return False

        help_req = self.pending_requests[request_id]
        help_req.response_text = response_text
        help_req.respondent_id = respondent_id
        help_req.responded_at = datetime.utcnow().isoformat()
        help_req.responded = True

        self.completed_requests[request_id] = help_req
        del self.pending_requests[request_id]
        return True

    def get_pending_requests(self) -> Dict[str, HelpRequest]:
        """Get all pending help requests."""
        return dict(self.pending_requests)

    def get_response(self, request_id: str) -> Optional[HelpRequest]:
        """Get a completed help request."""
        if request_id in self.completed_requests:
            return self.completed_requests[request_id]
        if request_id in self.pending_requests:
            return self.pending_requests[request_id]
        return None

    def to_response_object(self, help_req: HelpRequest) -> AgentResponse:
        """Convert a completed help request to an AgentResponse."""
        return AgentResponse(
            task_id=help_req.task_id,
            agent_id=self.agent_id,
            result_text=help_req.response_text or "",
            confidence_score=0.9 if help_req.responded else 0.0,
            metadata={
                "source": "help_agent",
                "request_id": help_req.id,
                "respondent_id": help_req.respondent_id,
                "responded": help_req.responded,
                "responded_at": help_req.responded_at
            }
        )
