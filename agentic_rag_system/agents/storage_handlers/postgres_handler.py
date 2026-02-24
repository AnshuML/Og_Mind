import psycopg2
from psycopg2.extras import execute_values
import json
from typing import List, Dict, Any

class PostgresHandler:
    def __init__(self, db_url: str):
        self.db_url = db_url
        self._ensure_table_exists()

    def _get_connection(self):
        return psycopg2.connect(self.db_url)

    def _ensure_table_exists(self):
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                # Enable pgvector extension if not exists
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                
                # Create table with vector support
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS rag_documents (
                        id UUID PRIMARY KEY,
                        tenant_id TEXT,
                        collection_name TEXT,
                        content TEXT,
                        embedding vector(768), -- Adjusted for nomic-embed-text or similar
                        metadata JSONB,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cur.execute("CREATE INDEX IF NOT EXISTS idx_tenant_coll ON rag_documents (tenant_id, collection_name);")
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    def insert_embeddings(self, tenant_id: str, collection_name: str, data: List[Dict[str, Any]]):
        conn = self._get_connection()
        try:
            import uuid
            with conn.cursor() as cur:
                rows = [
                    (
                        str(uuid.uuid4()),
                        tenant_id,
                        collection_name,
                        item['chunk'],
                        item['embedding'],
                        json.dumps(item['metadata'])
                    )
                    for item in data
                ]
                execute_values(cur, """
                    INSERT INTO rag_documents (id, tenant_id, collection_name, content, embedding, metadata)
                    VALUES %s
                """, rows)
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    def search(self, tenant_id: str, collection_name: str, query_embedding: List[float], k: int = 5):
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                # Cosine similarity using <=> operator in pgvector
                cur.execute("""
                    SELECT content, metadata, embedding <=> %s::vector AS distance
                    FROM rag_documents
                    WHERE tenant_id = %s AND collection_name = %s
                    ORDER BY distance ASC
                    LIMIT %s;
                """, (query_embedding, tenant_id, collection_name, k))
                
                results = []
                for row in cur.fetchall():
                    results.append({
                        "content": row[0],
                        "metadata": row[1],
                        "distance": row[2]
                    })
                return results
        finally:
            conn.close()
