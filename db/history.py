import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tribrain.db")

def get_connection():
    """Returns a connection to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the SQLite database schemas."""
    # Ensure directory exists
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    
    with get_connection() as conn:
        cursor = conn.cursor()
        
        # Create tasks table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            prompt TEXT,
            cli_agents_used TEXT,      -- JSON list/dict
            api_agents_used TEXT,      -- JSON list/dict
            rag_hits INTEGER,
            api_tokens_used INTEGER,   -- CLI = 0
            api_cost_usd REAL,         -- CLI = 0.0
            output TEXT,
            timestamp DATETIME
        );
        """)
        
        # Create rag_index table
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS rag_index (
            id TEXT PRIMARY KEY,
            title TEXT,
            tags TEXT,                 -- Comma separated or JSON list
            collection TEXT,           -- code_patterns, decisions, templates, errors
            created_at DATETIME
        );
        """)
        conn.commit()

def save_task(task_id: str, prompt: str, cli_agents: list, api_agents: list, 
              rag_hits: int, api_tokens: int, api_cost: float, output: str):
    """Saves an execution task to the tasks history."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT INTO tasks (id, prompt, cli_agents_used, api_agents_used, rag_hits, api_tokens_used, api_cost_usd, output, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            task_id,
            prompt,
            json.dumps(cli_agents),
            json.dumps(api_agents),
            rag_hits,
            api_tokens,
            api_cost,
            output,
            datetime.utcnow().isoformat()
        ))
        conn.commit()

def save_rag_index(doc_id: str, title: str, tags: str, collection: str):
    """Saves a RAG document index mapping."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
        INSERT OR REPLACE INTO rag_index (id, title, tags, collection, created_at)
        VALUES (?, ?, ?, ?, ?)
        """, (
            doc_id,
            title,
            tags,
            collection,
            datetime.utcnow().isoformat()
        ))
        conn.commit()

def get_all_rag_indexes() -> list:
    """Retrieves all indexed RAG documents for metadata scanning."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, title, tags, collection FROM rag_index")
        return [dict(row) for row in cursor.fetchall()]

# Run initialization when imported/run
init_db()
