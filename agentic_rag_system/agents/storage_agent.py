import chromadb
import uuid
from agents.base_agent import BaseAgent
from config import Config

class StorageAgent(BaseAgent):
    def __init__(self, collection_name=None):
        super().__init__("StorageAgent")
        self.collection_name = collection_name or Config.CURRENT_COLLECTION
        self.db_url = Config.CURRENT_DB_URL

    def _get_chroma_client(self):
        return chromadb.PersistentClient(path=Config.VECTOR_DB_DIR)

    def _store_postgresql(self, embeddings_data):
        self.log(f"Storing data in PostgreSQL: {self.db_url}")
        from agents.storage_handlers.postgres_handler import PostgresHandler
        handler = PostgresHandler(self.db_url)
        handler.insert_embeddings(
            tenant_id=Config.CURRENT_TENANT,
            collection_name=self.collection_name,
            data=embeddings_data
        )
        return f"Successfully stored {len(embeddings_data)} chunks in PostgreSQL."

    def _store_chroma(self, embeddings_data):
        client = self._get_chroma_client()
        # Read collection name at run-time (PHASE 16 FIX)
        # Config.CURRENT_COLLECTION is set by Config.apply_payload() before run()
        # so reading it here ensures we always use the user's chosen collection name.
        collection_name = Config.CURRENT_COLLECTION
        collection = client.get_or_create_collection(name=collection_name)
        
        self.log(f"Storing {len(embeddings_data)} items in ChromaDB (Collection: {collection_name})...")
        collection.add(
            ids=[str(uuid.uuid4()) for _ in embeddings_data],
            embeddings=[item['embedding'] for item in embeddings_data],
            documents=[item['chunk'] for item in embeddings_data],
            metadatas=[item['metadata'] for item in embeddings_data]
        )
        return f"Successfully stored {len(embeddings_data)} chunks in ChromaDB."

    def run(self, embeddings_data: list):
        if not embeddings_data:
            self.log("No data to store.")
            return "No data stored."

        if self.db_url and self.db_url.startswith("postgresql://"):
            return self._store_postgresql(embeddings_data)
        else:
            return self._store_chroma(embeddings_data)
