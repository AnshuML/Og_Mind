import chromadb
import uuid
from agents.base_agent import BaseAgent
from config import Config

class StorageAgent(BaseAgent):
    def __init__(self, collection_name="modular_rag_collection"):
        super().__init__("StorageAgent")
        self.client = chromadb.PersistentClient(path=Config.VECTOR_DB_DIR)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def run(self, embeddings_data: list):
        if not embeddings_data:
            self.log("No data to store.")
            return "No data stored."

        self.log(f"Storing {len(embeddings_data)} items in ChromaDB...")
        self.collection.add(
            ids=[str(uuid.uuid4()) for _ in embeddings_data],
            embeddings=[item['embedding'] for item in embeddings_data],
            documents=[item['chunk'] for item in embeddings_data],
            metadatas=[item['metadata'] for item in embeddings_data]
        )
        self.log("Storage completed.")
        return f"Successfully stored {len(embeddings_data)} chunks."
