"""
Streamlit UI for the Multi-Agent Memory System.
"""

import streamlit as st
import os
from pathlib import Path
from datetime import datetime
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.orchestrator import Orchestrator
from src.agents.wiki_agent import WikiAgent
from src.agents.rag_agent import RAGAgent
from src.agents.help_agent import HelpAgent
from src.memory.store import MemoryStore, VisibilityLevel
from src.ingest.pdf_ingest import ingest_pdf


# Initialize session state
if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = Orchestrator()
    st.session_state.embedding_model = None
    st.session_state.faiss_index = None
    st.session_state.documents = []

if "current_user" not in st.session_state:
    st.session_state.current_user = "user_001"

if "user_roles" not in st.session_state:
    st.session_state.user_roles = ["user", "team"]


def load_embedding_model():
    """Load embedding model lazily."""
    if st.session_state.embedding_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            with st.spinner("Loading embedding model..."):
                st.session_state.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        except ImportError:
            st.error("sentence-transformers not installed. Please install requirements.")
            return None
    return st.session_state.embedding_model


def load_faiss_index():
    """Load or create FAISS index."""
    import numpy as np
    try:
        import faiss
    except ImportError:
        st.error("FAISS not installed. Please install requirements.")
        return None

    if st.session_state.faiss_index is None:
        # Create new index
        embedding_dim = 384  # all-MiniLM-L6-v2 dimension
        st.session_state.faiss_index = faiss.IndexFlatL2(embedding_dim)

    return st.session_state.faiss_index


def add_documents_to_index(documents):
    """Add documents to FAISS index."""
    import numpy as np
    try:
        import faiss
    except ImportError:
        return False

    faiss_index = load_faiss_index()
    if not faiss_index or not documents:
        return False

    # Extract embeddings
    embeddings = [doc.get("embedding") for doc in documents if doc.get("embedding") is not None]
    if embeddings:
        embeddings_array = np.array(embeddings).astype('float32')
        faiss_index.add(embeddings_array)
        st.session_state.documents.extend(documents)
        st.session_state.orchestrator.rag_agent.set_documents(st.session_state.documents)
        return True
    return False


def render_sidebar():
    """Render sidebar with user info and navigation."""
    st.sidebar.title("🤖 Multi-Agent System")
    st.sidebar.markdown("---")

    # User section
    st.sidebar.subheader("👤 Current User")
    st.session_state.current_user = st.sidebar.text_input(
        "User ID", value=st.session_state.current_user
    )

    st.sidebar.markdown("**Roles:**")
    st.session_state.user_roles = st.sidebar.multiselect(
        "User Roles", ["user", "team", "admin"], default=st.session_state.user_roles
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Stats")
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.metric("Tasks", len(st.session_state.orchestrator.tasks))
    with col2:
        st.metric("Documents", len(st.session_state.documents))

    st.sidebar.markdown("---")
    return st.sidebar


def render_main_interface():
    """Render main chat/task interface."""
    st.header("Query Assistant")

    # Task input
    user_query = st.text_area(
        "Enter your question:",
        placeholder="例: Wikipedia に関する一般知識を取得 or 内部ドキュメントから情報を検索",
        height=100
    )

    col1, col2 = st.columns([4, 1])
    with col1:
        submit_button = st.button("🚀 Submit Task", use_container_width=True)
    with col2:
        clear_button = st.button("🔄 Clear", use_container_width=True)

    if clear_button:
        st.rerun()

    if submit_button and user_query.strip():
        with st.spinner("Processing task..."):
            task = st.session_state.orchestrator.process_task(
                user_id=st.session_state.current_user,
                prompt=user_query,
                user_roles=st.session_state.user_roles
            )

            # Display results
            st.success("✅ Task completed!")
            st.subheader("📋 Task Results")

            with st.expander("Task Metadata", expanded=False):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Task ID", task.id[:8])
                with col2:
                    st.metric("Status", task.status)
                with col3:
                    st.metric("Agents Called", len(task.agent_responses))

            st.subheader("🤖 Agent Responses")
            for agent_id, response in task.agent_responses.items():
                with st.expander(f"{agent_id} (confidence: {response.confidence_score:.2%})", expanded=True):
                    st.write(response.result_text)
                    if response.evidence:
                        st.markdown("**Evidence:**")
                        for ev in response.evidence:
                            with st.container(border=True):
                                st.caption(f"Source: {ev.get('source_id')} | Score: {ev.get('score', 0):.2%}")
                                st.write(ev.get('chunk_text', '')[:200] + "...")

            st.subheader("📝 Final Response")
            st.info(task.final_response)

            # Offer to save to memory manually
            if st.button("💾 Save to Memory", key=f"save_{task.id}"):
                st.success("Saved to memory!")


def render_memory_browser():
    """Render memory browser interface."""
    st.header("💾 Memory Browser")

    memory_store = st.session_state.orchestrator.get_memory_store()

    # Filter options
    col1, col2, col3 = st.columns(3)
    with col1:
        memory_type = st.radio("Memory Type", ["Episodic", "Semantic", "Short-term"])
    with col2:
        visibility_filter = st.multiselect(
            "Visibility", 
            [v.value for v in VisibilityLevel],
            default=["team", "org", "public"]
        )
    with col3:
        tag_filter = st.text_input("Filter by tag", "")

    # Retrieve memories
    if memory_type == "Episodic":
        memories = memory_store.get_episodic_by_user_and_access(
            st.session_state.current_user,
            st.session_state.user_roles
        )
    elif memory_type == "Semantic":
        memories = memory_store.get_semantic_by_user_and_access(
            st.session_state.current_user,
            st.session_state.user_roles
        )
    else:
        memories = memory_store.get_short_term_history()

    # Display memories
    if memories:
        st.subheader(f"📚 {len(memories)} {memory_type} Memories")
        for i, mem in enumerate(memories):
            if isinstance(mem, dict):
                # Short-term history
                with st.expander(f"[{i}] {str(mem.get('timestamp', ''))[:19]}", expanded=False):
                    st.json(mem.get('data', {}))
            else:
                # Episodic or Semantic
                with st.expander(f"[{i}] {mem.text_preview}", expanded=False):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**Owner:** {mem.owner_id}")
                        st.markdown(f"**Visibility:** {mem.visibility}")
                        st.markdown(f"**Tags:** {', '.join(mem.tags)}")
                        st.markdown(f"**Created:** {mem.created_at}")
                    with col2:
                        if st.button("🗑️ Delete", key=f"del_{mem.id}"):
                            memory_store.delete_memory(mem.id, memory_type.lower())
                            st.rerun()
                    st.divider()
                    st.markdown("**Content:**")
                    st.write(mem.full_text[:500] + "..." if len(mem.full_text) > 500 else mem.full_text)
    else:
        st.info("No memories found.")


def render_pdf_ingestion():
    """Render PDF ingestion interface."""
    st.header("📄 Document Ingestion")

    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file:
        # Save uploaded file temporarily
        temp_dir = Path("./data/pdfs")
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / uploaded_file.name

        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.success(f"✅ Uploaded: {uploaded_file.name}")

        if st.button("🔄 Process PDF"):
            with st.spinner("Ingesting PDF..."):
                try:
                    embedding_model = load_embedding_model()
                    if embedding_model is None:
                        st.error("Could not load embedding model.")
                        return

                    documents = ingest_pdf(str(temp_path), embedding_model=embedding_model)
                    st.write(f"Extracted {len(documents)} document chunks.")

                    # Add to FAISS index
                    if add_documents_to_index(documents):
                        st.success("✅ Documents indexed and added to RAG system!")
                    else:
                        st.warning("Could not index documents.")

                except Exception as e:
                    st.error(f"Error processing PDF: {e}")

    # Show ingested documents
    if st.session_state.documents:
        st.subheader("📊 Ingested Documents")
        st.write(f"Total documents: {len(st.session_state.documents)}")
        for doc in st.session_state.documents[:5]:  # Show first 5
            with st.expander(f"{doc.get('filename')} - Chunk {doc.get('chunk_index')}"):
                st.write(doc.get('text', '')[:300] + "...")


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Multi-Agent Memory System",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Custom CSS
    st.markdown("""
    <style>
    .main { padding-top: 1rem; }
    </style>
    """, unsafe_allow_html=True)

    render_sidebar()

    # Main navigation
    tab1, tab2, tab3 = st.tabs(["💬 Query", "💾 Memory", "📄 Documents"])

    with tab1:
        render_main_interface()

    with tab2:
        render_memory_browser()

    with tab3:
        render_pdf_ingestion()


if __name__ == "__main__":
    main()
