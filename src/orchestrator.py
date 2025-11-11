"""
Orchestrator: Manages task routing, agent coordination, and response aggregation.
"""

import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime
from .agents.base import Agent, AgentRequest, AgentResponse
from .agents.wiki_agent import WikiAgent
from .agents.rag_agent import RAGAgent
from .agents.help_agent import HelpAgent
from .memory.store import MemoryStore, MemoryEntry, VisibilityLevel


class Task:
    """Represents a user task to be executed."""
    
    def __init__(self, user_id: str, prompt: str, user_roles: List[str]):
        self.id = str(uuid.uuid4())
        self.user_id = user_id
        self.prompt = prompt
        self.user_roles = user_roles
        self.created_at = datetime.utcnow().isoformat()
        self.status = "pending"  # pending, in_progress, completed, failed
        self.agent_responses: Dict[str, AgentResponse] = {}
        self.final_response = None
        self.confidence_threshold = 0.6  # Threshold for HelpAgent trigger


class Orchestrator:
    """Main orchestrator coordinating agents and memory."""

    def __init__(
        self,
        wiki_agent: Optional[Agent] = None,
        rag_agent: Optional[Agent] = None,
        help_agent: Optional[Agent] = None,
        memory_store: Optional[MemoryStore] = None
    ):
        self.wiki_agent = wiki_agent or WikiAgent()
        self.rag_agent = rag_agent or RAGAgent()
        self.help_agent = help_agent or HelpAgent()
        self.memory_store = memory_store or MemoryStore()
        
        self.tasks: Dict[str, Task] = {}
        self.agents_to_call = []

    def process_task(self, user_id: str, prompt: str, user_roles: List[str] = None) -> Task:
        """
        Main entry point for processing a user task.
        Routes to appropriate agents and aggregates responses.
        """
        user_roles = user_roles or ["user"]
        task = Task(user_id=user_id, prompt=prompt, user_roles=user_roles)
        self.tasks[task.id] = task
        task.status = "in_progress"

        try:
            # Step 1: Classify task (which agents to call)
            agents_to_call = self._classify_task(prompt)

            # Step 2: Call agents in parallel (simulated sequentially here)
            for agent_class in agents_to_call:
                agent_request = AgentRequest(
                    task_id=task.id,
                    user_id=user_id,
                    prompt=prompt,
                    max_tokens=500,
                    timeout_s=30
                )
                
                if agent_class == "wiki":
                    response = self.wiki_agent.execute(agent_request)
                elif agent_class == "rag":
                    response = self.rag_agent.execute(agent_request)
                else:
                    continue

                task.agent_responses[response.agent_id] = response

            # Step 3: Aggregate responses
            final_response = self._aggregate_responses(task)

            # Step 4: Check if HelpAgent needed (low confidence)
            max_confidence = max(
                [r.confidence_score for r in task.agent_responses.values()],
                default=0.0
            )
            if max_confidence < task.confidence_threshold:
                # Trigger HelpAgent
                help_response = self._trigger_help_agent(task, prompt, user_id)
                # In a real system, we'd wait for human response
                # For now, just mark as pending
                task.agent_responses["help_agent"] = help_response

            # Step 5: Save to memory
            self._save_to_memory(task, user_id, user_roles)

            task.final_response = final_response
            task.status = "completed"

        except Exception as e:
            task.status = "failed"
            task.final_response = f"Task failed: {str(e)}"

        return task

    def _classify_task(self, prompt: str) -> List[str]:
        """
        Classify the task and determine which agents to call.
        Simple heuristic-based classification for now.
        """
        agents = []
        
        # Simple keyword-based routing
        prompt_lower = prompt.lower()
        
        # Check if task requires external knowledge (Wikipedia)
        if any(keyword in prompt_lower for keyword in ["wikipedia", "general knowledge", "外部知識", "history"]):
            agents.append("wiki")
        
        # Check if task requires internal documents (RAG)
        if any(keyword in prompt_lower for keyword in ["document", "pdf", "内部", "社内", "ドキュメント"]):
            agents.append("rag")
        
        # Default: try both
        if not agents:
            agents = ["wiki", "rag"]
        
        return agents

    def _aggregate_responses(self, task: Task) -> str:
        """Aggregate responses from all agents into final answer."""
        if not task.agent_responses:
            return "No agent responses available."
        
        # Simple aggregation: concatenate with confidence scores
        parts = []
        for agent_id, response in task.agent_responses.items():
            parts.append(f"**{agent_id}** (confidence: {response.confidence_score:.2f}):\n{response.result_text}")
        
        return "\n\n---\n\n".join(parts)

    def _trigger_help_agent(self, task: Task, prompt: str, user_id: str) -> AgentResponse:
        """Trigger HelpAgent to request human input."""
        help_request = AgentRequest(
            task_id=task.id,
            user_id=user_id,
            prompt=prompt
        )
        return self.help_agent.execute(help_request)

    def _save_to_memory(self, task: Task, user_id: str, user_roles: List[str]) -> None:
        """Save task results to memory."""
        # Create episodic entry
        episodic_entry = MemoryEntry(
            id=task.id,
            owner_id=user_id,
            text_preview=task.prompt[:100],
            full_text=f"Task: {task.prompt}\n\nResult: {task.final_response}",
            visibility=VisibilityLevel.TEAM,
            roles_allowed=user_roles,
            tags=["task", "completed"],
            created_at=task.created_at,
            updated_at=datetime.utcnow().isoformat()
        )
        self.memory_store.add_episodic(episodic_entry)

        # Add to short-term history
        self.memory_store.add_short_term({
            "task_id": task.id,
            "user_id": user_id,
            "prompt": task.prompt,
            "responses": {aid: r.to_dict() for aid, r in task.agent_responses.items()}
        })

    def get_memory_store(self) -> MemoryStore:
        """Get reference to memory store."""
        return self.memory_store

    def get_task(self, task_id: str) -> Optional[Task]:
        """Retrieve a task by ID."""
        return self.tasks.get(task_id)

    def list_tasks(self, user_id: str, limit: int = 10) -> List[Task]:
        """List tasks for a user."""
        user_tasks = [t for t in self.tasks.values() if t.user_id == user_id]
        return user_tasks[-limit:]
