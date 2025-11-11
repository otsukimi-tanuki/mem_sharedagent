"""
WikiAgent: Fetches and summarizes information from Wikipedia.
"""

import wikipedia
from typing import List, Dict, Any
from .base import Agent, AgentRequest, AgentResponse


class WikiAgent(Agent):
    """Agent that retrieves information from Wikipedia."""

    def __init__(self):
        super().__init__(agent_id="wiki_agent", name="WikiAgent")

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute Wikipedia search and summarization."""
        try:
            # Try to search Wikipedia
            search_results = wikipedia.search(request.prompt, results=3)
            if not search_results:
                return self._generate_response(
                    task_id=request.task_id,
                    result_text="No Wikipedia articles found for the given query.",
                    confidence_score=0.0,
                    evidence=[]
                )

            # Fetch the first result
            try:
                page = wikipedia.page(search_results[0])
            except wikipedia.exceptions.DisambiguationError as e:
                # If disambiguation, use the first option
                page = wikipedia.page(e.options[0])

            # Get summary (limited to ~500 tokens equivalent)
            summary = page.summary[:1000]  # Rough token limit
            evidence = [{
                "source_id": "wikipedia_" + page.title,
                "score": 0.9,
                "chunk_text": summary
            }]

            return self._generate_response(
                task_id=request.task_id,
                result_text=summary,
                confidence_score=0.85,
                evidence=evidence,
                metadata={"source": "wikipedia", "article_title": page.title, "url": page.url}
            )

        except Exception as e:
            return self._generate_response(
                task_id=request.task_id,
                result_text=f"WikiAgent error: {str(e)}",
                confidence_score=0.0,
                metadata={"error": str(e)}
            )
