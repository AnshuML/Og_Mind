import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from agents.base_agent import BaseAgent
from config import Config

class EmbeddingAgent(BaseAgent):
    def __init__(self):
        super().__init__("EmbeddingAgent")
        self.auth = (Config.OLLAMA_USERNAME, Config.OLLAMA_PASSWORD)
        self.host = Config.OLLAMA_HOST

    def run(self, chunks_data: list):
        embeddings_data = []
        self.log(f"Generating embeddings for {len(chunks_data)} chunks using {Config.EMBED_PROVIDER}...")
        for item in chunks_data:
            try:
                # Nomic Embed Text works best with task-specific prefixes
                emb_text = f"search_document: {item['chunk']}"
                embedding = self._get_ollama_embedding(emb_text)
                
                if embedding:
                    item['embedding'] = embedding
                    embeddings_data.append(item)
            except Exception as e:
                self.log(f"Failed to generate embedding for a chunk: {str(e)}")
        
        self.log(f"Embedding generation completed successfully - Generated {len(embeddings_data)} embeddings")
        return embeddings_data

    @retry(
        stop=stop_after_attempt(Config.OLLAMA_RETRIES), 
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception_type((requests.exceptions.ConnectionError, requests.exceptions.Timeout, ConnectionResetError))
    )
    def _get_ollama_embedding(self, text):
        payload = {
            "model": Config.OLLAMA_EMBED_MODEL, 
            "prompt": text,
            "options": {"num_ctx": Config.OLLAMA_NUM_CTX}
        }
        try:
            res = requests.post(
                f"{self.host}/api/embeddings", 
                json=payload, 
                auth=self.auth, 
                verify=False,
                timeout=Config.REQUEST_TIMEOUT
            )
            if res.status_code == 200:
                return res.json().get("embedding", [])
            elif res.status_code == 429:
                self.log("Ollama Rate Limit (429). Retrying...")
                raise requests.exceptions.RequestException("Rate limit")
        except requests.exceptions.ConnectionError as e:
            self.log(f"Ollama Connection Error: {str(e)}. Retrying...")
            raise
        return []

    def generate_single_embedding(self, text: str):
        """Generates an embedding for a single text string (useful for queries)."""
        try:
            return self._get_ollama_embedding(text)
        except Exception as e:
            self.log(f"Failed to generate single embedding: {str(e)}")
            return None
