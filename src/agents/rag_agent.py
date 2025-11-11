"""
RAGAgent: Retrieves information from internal PDF documents using RAG.
"""

from typing import List, Dict, Any, Optional
from .base import Agent, AgentRequest, AgentResponse


class RAGAgent(Agent):
    """Agent that retrieves information from internal documents (RAG)."""

    def __init__(self, faiss_index=None, embedding_model=None):
        super().__init__(agent_id="rag_agent", name="RAGAgent")
        self.faiss_index = faiss_index
        self.embedding_model = embedding_model
        self.documents = []  # Will be populated during ingestion

    def set_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Set the document collection for search."""
        self.documents = documents

    def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute RAG search in documents."""
        try:
            if not self.embedding_model or not self.faiss_index:
                return self._generate_response(
                    task_id=request.task_id,
                    result_text="RAGAgent not initialized with embedding model or FAISS index.",
                    confidence_score=0.0
                )

            if len(self.documents) == 0:
                return self._generate_response(
                    task_id=request.task_id,
                    result_text="No documents loaded for RAG search.",
                    confidence_score=0.0
                )

            # Embed the query
            query_embedding = self.embedding_model.encode(request.prompt, convert_to_numpy=True)

            # Search in FAISS
            distances, indices = self.faiss_index.search([query_embedding], k=3)

            if indices[0][0] == -1:  # No results
                return self._generate_response(
                    task_id=request.task_id,
                    result_text="No relevant documents found.",
                    confidence_score=0.0
                )

            # Collect evidence
            evidence = []
            result_texts = []
            for i, idx in enumerate(indices[0]):
                if idx < len(self.documents):
                    doc = self.documents[idx]
                    score = float(1.0 / (1.0 + distances[0][i]))  # Convert distance to similarity
                    evidence.append({
                        "source_id": doc.get("id", f"doc_{idx}"),
                        "score": score,
                        "chunk_text": doc.get("text", "")[:300]  # Limit display
                    })
                    result_texts.append(doc.get("text", "")[:300])

            result_text = "\n\n".join(result_texts)
            confidence = float(1.0 / (1.0 + distances[0][0])) if len(distances[0]) > 0 else 0.0

            return self._generate_response(
                task_id=request.task_id,
                result_text=result_text,
                confidence_score=min(confidence, 0.95),
                evidence=evidence,
                metadata={"source": "rag", "num_results": len(evidence)}
            )

        except Exception as e:
            return self._generate_response(
                task_id=request.task_id,
                result_text=f"RAGAgent error: {str(e)}",
                confidence_score=0.0,
                metadata={"error": str(e)}
            )
