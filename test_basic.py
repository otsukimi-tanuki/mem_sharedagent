"""
Simple test suite for the multi-agent system.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.orchestrator import Orchestrator, Task
from src.agents.base import AgentRequest, AgentResponse
from src.memory.store import MemoryStore, MemoryEntry, VisibilityLevel


def test_agent_request_response():
    """Test agent request/response creation."""
    req = AgentRequest(
        task_id="test_001",
        user_id="user_001",
        prompt="Test query"
    )
    assert req.task_id == "test_001"
    assert req.user_id == "user_001"

    resp = AgentResponse(
        task_id="test_001",
        agent_id="wiki_agent",
        result_text="Test result",
        confidence_score=0.85
    )
    assert resp.confidence_score == 0.85
    print("✅ test_agent_request_response passed")


def test_memory_store():
    """Test memory store creation and retrieval."""
    store = MemoryStore()

    # Create and add entry
    entry = MemoryEntry(
        id="entry_001",
        owner_id="user_001",
        text_preview="Test memory",
        full_text="This is a test memory entry.",
        visibility=VisibilityLevel.TEAM,
        roles_allowed=["user", "team"],
        tags=["test", "memory"]
    )
    store.add_semantic(entry)

    # Retrieve with access check
    results = store.get_semantic_by_user_and_access(
        user_id="user_001",
        allowed_roles=["user", "team"]
    )
    assert len(results) == 1
    assert results[0].text_preview == "Test memory"
    print("✅ test_memory_store passed")


def test_memory_acl():
    """Test access control in memory store."""
    store = MemoryStore()

    # Private entry
    private_entry = MemoryEntry(
        id="private_001",
        owner_id="user_001",
        text_preview="Private",
        full_text="Private data",
        visibility=VisibilityLevel.PRIVATE,
        roles_allowed=[],
        tags=[]
    )
    store.add_semantic(private_entry)

    # Owner can access
    owner_results = store.get_semantic_by_user_and_access(
        user_id="user_001",
        allowed_roles=["user"]
    )
    assert len(owner_results) == 1

    # Other user cannot access
    other_results = store.get_semantic_by_user_and_access(
        user_id="user_002",
        allowed_roles=["user"]
    )
    assert len(other_results) == 0
    print("✅ test_memory_acl passed")


def test_orchestrator_task():
    """Test orchestrator task creation."""
    orchestrator = Orchestrator()

    # Create task
    task = orchestrator.process_task(
        user_id="user_001",
        prompt="Test query",
        user_roles=["user"]
    )

    assert task.status == "completed"
    assert len(task.agent_responses) > 0
    print(f"✅ test_orchestrator_task passed (agents called: {len(task.agent_responses)})")


def test_memory_persistence():
    """Test memory export/import."""
    import json
    import tempfile

    store = MemoryStore()

    # Add entry
    entry = MemoryEntry(
        id="export_test",
        owner_id="user_001",
        text_preview="Export test",
        full_text="Testing export",
        visibility=VisibilityLevel.ORG,
        roles_allowed=[],
        tags=["export"]
    )
    store.add_episodic(entry)

    # Export
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
        temp_file = f.name

    store.export_to_json(temp_file)

    # Import to new store
    new_store = MemoryStore()
    new_store.import_from_json(temp_file)

    results = new_store.get_episodic_by_user_and_access(
        user_id="user_001",
        allowed_roles=[]
    )
    assert len(results) > 0

    # Cleanup
    import os
    os.unlink(temp_file)
    print("✅ test_memory_persistence passed")


def run_all_tests():
    """Run all tests."""
    print("Running tests...\n")

    try:
        test_agent_request_response()
        test_memory_store()
        test_memory_acl()
        test_memory_persistence()
        test_orchestrator_task()
        print("\n✅ All tests passed!")
        return True
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
