import os
import chromadb
import logging
from db.history import save_rag_index

logger = logging.getLogger("tribrain.rag_manager")

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "db")
CHROMA_PATH = os.path.join(DB_DIR, "chroma")

# Ensure db directory exists
os.makedirs(DB_DIR, exist_ok=True)

# Initialize ChromaDB client
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

# Valid collections
COLLECTIONS = ["code_patterns", "decisions", "templates", "errors"]

def get_collection(name: str):
    """Retrieves or creates a ChromaDB collection."""
    if name not in COLLECTIONS:
        name = "code_patterns"  # fallback
    return chroma_client.get_or_create_collection(name=name)

def add_document_to_rag(doc_id: str, title: str, tags: list, collection_name: str, compressed_data: dict):
    """Saves a compressed snippet to ChromaDB and its index metadata to SQLite."""
    if collection_name not in COLLECTIONS:
        collection_name = "code_patterns"
        
    # Format tags for SQLite (comma-separated string)
    tags_str = ", ".join(tags) if isinstance(tags, list) else str(tags)
    
    # Save index meta to SQLite
    save_rag_index(doc_id, title, tags_str, collection_name)
    
    # Save document to ChromaDB
    collection = get_collection(collection_name)
    
    # Document content consists of the snippet and core structure for searchability
    doc_content = f"Title: {title}\nStructure: {compressed_data.get('core_structure', '')}\nSnippet:\n{compressed_data.get('snippet', '')}"
    
    # Metadata for ChromaDB
    metadata = {
        "title": title,
        "tags": tags_str,
        "type": compressed_data.get("type", collection_name),
        "full_ref": compressed_data.get("full_ref", "")
    }
    
    collection.upsert(
        ids=[doc_id],
        documents=[doc_content],
        metadatas=[metadata]
    )
    logger.info(f"Document {doc_id} successfully added to RAG collection '{collection_name}'")

def retrieve_documents_by_ids(doc_mappings: list) -> list:
    """Retrieves documents from ChromaDB based on a list of dicts specifying id and collection.
    
    doc_mappings format: [{'id': 'some_id', 'collection': 'some_coll'}, ...]
    """
    results = []
    for mapping in doc_mappings:
        doc_id = mapping.get("id")
        coll_name = mapping.get("collection")
        if not doc_id or not coll_name:
            continue
            
        try:
            collection = get_collection(coll_name)
            data = collection.get(ids=[doc_id])
            if data and data.get("documents"):
                results.append({
                    "id": doc_id,
                    "collection": coll_name,
                    "document": data["documents"][0],
                    "metadata": data["metadatas"][0] if data.get("metadatas") else {}
                })
        except Exception as e:
            logger.error(f"Error retrieving document {doc_id} from {coll_name}: {e}")
            
    return results
