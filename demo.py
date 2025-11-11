"""
Quick demo script to test orchestrator without Streamlit UI.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.orchestrator import Orchestrator


def demo():
    """Run a simple demo."""
    print("=" * 60)
    print("Multi-Agent System Demo")
    print("=" * 60)

    orchestrator = Orchestrator()

    # Demo queries
    queries = [
        "Python について Wikipedia で情報を探して",
        "機械学習について一般知識を検索してください",
        "内部ドキュメントから情報を取得",
    ]

    for i, query in enumerate(queries, 1):
        print(f"\n--- Query {i} ---")
        print(f"Prompt: {query}\n")

        task = orchestrator.process_task(
            user_id="demo_user",
            prompt=query,
            user_roles=["user", "team"]
        )

        print(f"Task ID: {task.id}")
        print(f"Status: {task.status}")
        print(f"Agents Called: {list(task.agent_responses.keys())}\n")

        for agent_id, response in task.agent_responses.items():
            print(f"📊 {agent_id}")
            print(f"   Confidence: {response.confidence_score:.2%}")
            print(f"   Result: {response.result_text[:200]}...")
            if response.evidence:
                print(f"   Evidence count: {len(response.evidence)}")
            print()

    # Memory stats
    memory = orchestrator.get_memory_store()
    print("\n" + "=" * 60)
    print("Memory Stats")
    print("=" * 60)
    print(f"Episodic Memories: {len(memory.episodic_memories)}")
    print(f"Semantic Memories: {len(memory.semantic_memories)}")
    print(f"Short-term History: {len(memory.short_term_history)}")


if __name__ == "__main__":
    demo()
