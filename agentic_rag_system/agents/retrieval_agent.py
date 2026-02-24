import os
import numpy as np
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from agents.base_agent import BaseAgent
from config import Config

class RetrievalAgent(BaseAgent):
    def __init__(self, vector_db_client=None):
        super().__init__("RetrievalAgent")
        self.vector_db_client = vector_db_client # Can be Chroma or Postgres
        
    def run(self, input_data: Dict[str, Any]):
        """Standard run method for BaseAgent compliance."""
        return self.search(**input_data)
    def _calculate_mmr(self, query_embedding: np.ndarray, doc_embeddings: List[np.ndarray], lambda_param: float = 0.5, k: int = 5) -> List[int]:
        """Maximal Marginal Relevance algorithm for diversity."""
        if not doc_embeddings:
            return []
            
        selected_indices = []
        unselected_indices = list(range(len(doc_embeddings)))
        
        # 1. Similarity to query
        query_sims = [np.dot(query_embedding, doc_emb) / (np.linalg.norm(query_embedding) * np.linalg.norm(doc_emb)) for doc_emb in doc_embeddings]
        
        # Start with the most similar one
        current_id = np.argmax(query_sims)
        selected_indices.append(current_id)
        unselected_indices.remove(current_id)
        
        while len(selected_indices) < k and unselected_indices:
            mmr_scores = []
            for i in unselected_indices:
                # Similarity to query
                sim_to_query = query_sims[i]
                
                # Max similarity to already selected docs
                sim_to_selected = max([np.dot(doc_embeddings[i], doc_embeddings[j]) / (np.linalg.norm(doc_embeddings[i]) * np.linalg.norm(doc_embeddings[j])) for j in selected_indices])
                
                mmr_score = lambda_param * sim_to_query - (1 - lambda_param) * sim_to_selected
                mmr_scores.append((mmr_score, i))
                
            mmr_scores.sort(reverse=True)
            selected_indices.append(mmr_scores[0][1])
            unselected_indices.remove(mmr_scores[0][1])
            
        return selected_indices

    def search(self, query: str, query_embedding: List[float], tenant_id: str, collection_name: str, k: int = 5, use_mmr: bool = True, use_hybrid: bool = True):
        self.log(f"Searching for query in collection '{collection_name}' for tenant '{tenant_id}'...")
        
        docs = []
        embeddings = []
        metadatas = []

        # 1. Retrieval Stage (Vector)
        if Config.CURRENT_DB_URL and Config.CURRENT_DB_URL.startswith("postgresql://"):
            from agents.storage_handlers.postgres_handler import PostgresHandler
            handler = PostgresHandler(Config.CURRENT_DB_URL)
            db_results = handler.search(tenant_id, collection_name, query_embedding, k=k*4 if use_mmr or use_hybrid else k)
            for res in db_results:
                docs.append(res['content'])
                metadatas.append(res['metadata'])
        else:
            import chromadb
            client = chromadb.PersistentClient(path=Config.VECTOR_DB_DIR)
            collection = client.get_or_create_collection(name=collection_name)
            
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=k * 4 if use_mmr or use_hybrid else k,
                include=["documents", "metadatas", "embeddings"]
            )
            if results['documents'][0]:
                docs = results['documents'][0]
                metadatas = results['metadatas'][0]
                embeddings = results['embeddings'][0] if results.get('embeddings') else None
        
        if not docs:
            self.log("No relevant documents found.")
            return []

        # 2. Hybrid Search Stage (BM25)
        if use_hybrid and len(docs) > 1:
            self.log("Applying BM25 re-ranking for keyword accuracy...")
            tokenized_corpus = [doc.lower().split() for doc in docs]
            bm25 = BM25Okapi(tokenized_corpus)
            tokenized_query = query.lower().split()
            bm25_scores = bm25.get_scores(tokenized_query)
            
            # Combine scores (Simple weighted average or sorting)
            # Since vector results are already somewhat sorted, we use BM25 to boost
            combined_results = []
            for i in range(len(docs)):
                combined_results.append({
                    "content": docs[i],
                    "metadata": metadatas[i],
                    "embedding": embeddings[i] if embeddings is not None else None,
                    "bm25_score": bm25_scores[i]
                })
            
            # Re-sort based on BM25 boost
            combined_results.sort(key=lambda x: x['bm25_score'], reverse=True)
            docs = [r['content'] for r in combined_results]
            metadatas = [r['metadata'] for r in combined_results]
            embeddings = [r['embedding'] for r in combined_results]

        # 3. Diversification Stage (MMR)
        final_docs = []
        if use_mmr and embeddings is not None:
            self.log("Applying MMR for diversity...")
            q_emb = np.array(query_embedding)
            d_embs = [np.array(e) for e in embeddings]
            selected_idx = self._calculate_mmr(q_emb, d_embs, k=k)
            for idx in selected_idx:
                final_docs.append({
                    "content": docs[idx],
                    "metadata": metadatas[idx]
                })
        else:
            for i in range(min(k, len(docs))):
                final_docs.append({
                    "content": docs[i],
                    "metadata": metadatas[i]
                })
                
        self.log(f"Retrieved {len(final_docs)} diverse chunks.")
        return final_docs
