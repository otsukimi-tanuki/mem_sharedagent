"""
Ingest pipeline for PDF documents.
"""

import os
from typing import List, Dict, Any
import uuid


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF using PyMuPDF."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(pdf_path)
        text = ""
        for page_num in range(len(doc)):
            page = doc[page_num]
            text += page.get_text()
        doc.close()
        return text
    except ImportError:
        return ""
    except Exception as e:
        print(f"Error extracting text from {pdf_path}: {e}")
        return ""


def split_text_into_chunks(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks."""
    chunks = []
    sentences = text.split("。")  # Japanese period or period
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) < chunk_size:
            current_chunk += sentence + "。"
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence + "。"
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks


def create_documents_from_chunks(
    filename: str,
    chunks: List[str],
    embedding_model=None
) -> List[Dict[str, Any]]:
    """Convert text chunks into document entries with embeddings."""
    documents = []
    
    for i, chunk in enumerate(chunks):
        doc_id = str(uuid.uuid4())
        doc = {
            "id": doc_id,
            "filename": filename,
            "chunk_index": i,
            "text": chunk,
            "embedding": None
        }
        
        # Create embedding if model provided
        if embedding_model:
            try:
                embedding = embedding_model.encode(chunk, convert_to_numpy=True)
                doc["embedding"] = embedding
            except Exception as e:
                print(f"Error embedding chunk {i}: {e}")
        
        documents.append(doc)
    
    return documents


def ingest_pdf(
    pdf_path: str,
    embedding_model=None,
    chunk_size: int = 300
) -> List[Dict[str, Any]]:
    """
    Main ingestion pipeline:
    1. Extract text from PDF
    2. Split into chunks
    3. Create embeddings
    4. Return document list
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    
    # Extract text
    text = extract_text_from_pdf(pdf_path)
    if not text:
        raise ValueError(f"Could not extract text from {pdf_path}")
    
    # Split into chunks
    chunks = split_text_into_chunks(text, chunk_size=chunk_size)
    
    # Create documents with embeddings
    filename = os.path.basename(pdf_path)
    documents = create_documents_from_chunks(filename, chunks, embedding_model)
    
    return documents
