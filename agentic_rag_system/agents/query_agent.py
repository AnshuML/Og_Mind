import requests
import re
import os
import chromadb
import urllib3
from typing import Dict, Any
from tenacity import retry, stop_after_attempt, wait_exponential
from agents.base_agent import BaseAgent
from config import Config

# Suppress InsecureRequestWarning
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

class QueryAgent(BaseAgent):
    def __init__(self, collection_name="modular_rag_collection"):
        super().__init__("QueryAgent")
        self.auth = (Config.OLLAMA_USERNAME, Config.OLLAMA_PASSWORD)
        self.host = Config.OLLAMA_HOST
        self.client = chromadb.PersistentClient(path=Config.VECTOR_DB_DIR)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def run(self, query: str) -> Dict[str, Any]:
        self.log(f"Processing query: {query}")
        try:
            # 1. Generation embedding
            from agents.embedding_agent import EmbeddingAgent
            embed_agent = EmbeddingAgent()
            query_text_prefixed = f"search_query: {query}"
            embedding = embed_agent.generate_single_embedding(query_text_prefixed)

            if not embedding:
                return {"error": "Failed to generate query embedding."}
            
            # 2. Advanced Retrieval (Strict Filtering + MMR)
            from agents.retrieval_agent import RetrievalAgent
            retriever = RetrievalAgent()
            
            # --- DYNAMIC K SELECTION (PHASE 15) ---
            # If it's a summary query, we need more context for a 'global' view
            is_summary = any(word in query.lower() for word in ["summarize", "summary", "overview", "brief", "points", "total"])
            retrieval_k = Config.DEFAULT_RETRIEVAL_K * 2 if is_summary else Config.DEFAULT_RETRIEVAL_K
            
            top_chunks = retriever.search(
                query=query,
                query_embedding=embedding,
                tenant_id=Config.CURRENT_TENANT,
                collection_name=Config.CURRENT_COLLECTION,
                k=retrieval_k,
                use_mmr=True
            )
            
            if not top_chunks:
                return {"error": "I couldn't find any relevant information in the documents."}

            context = "\n\n".join([item['content'] for item in top_chunks])
            self.log(f"Retrieved Context: {context[:200]}...")
            
            raw_answer = self._generate_answer_ollama(query, context)
            
            # --- STRUCTURED PARSING ---
            # 1. Extract Thinking Process
            thought_process = ""
            thought_match = re.search(r'<thought>(.*?)</thought>', raw_answer, re.DOTALL | re.IGNORECASE)
            if thought_match:
                thought_process = thought_match.group(1).strip()
                raw_answer = re.sub(r'<thought>.*?</thought>', '', raw_answer, flags=re.DOTALL | re.IGNORECASE).strip()

            # 2. Extract Sources
            sources = []
            source_matches = re.findall(r'\[Source:\s*(.*?)\]', raw_answer)
            if source_matches:
                sources = list(set(source_matches))

            # --- PHASE 16: SMART EXPORT ---
            from agents.export_agent import ExportAgent, detect_format_from_query
            export_agent = ExportAgent()
            fmt = detect_format_from_query(query)
            export_results = export_agent.run(answer=raw_answer.strip(), format=fmt, query=query)

            # Build user-facing download_links with full local paths or S3 URLs
            download_links = {}
            for key, val in export_results.items():
                if key.startswith("cloud_"):
                    continue  # Already included under the base key
                if val.startswith("http"):
                    download_links[key] = val  # S3 URL
                else:
                    # Local file path
                    local_full = os.path.join(Config.REPORTS_DIR, val)
                    download_links[key] = local_full

            return {
                "answer": raw_answer.strip(),
                "thought_process": thought_process,
                "sources": sources,
                "context_used": len(top_chunks),
                "download_links": download_links,
                "report_format": fmt
            }
        except Exception as e:
            return {"error": f"Query processing failed: {str(e)}"}
        except Exception as e:
            return f"Query processing failed: {str(e)}"

    @retry(stop=stop_after_attempt(Config.OLLAMA_RETRIES), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _get_ollama_embedding(self, text):
        import time
        start_time = time.time()
        payload = {
            "model": Config.OLLAMA_EMBED_MODEL, 
            "prompt": text,
            "options": {"num_ctx": Config.OLLAMA_NUM_CTX}
        }
        try:
            self.log(f"Requesting embedding from {self.host} with model {Config.OLLAMA_EMBED_MODEL}...")
            res = requests.post(
                f"{self.host}/api/embeddings", 
                json=payload, 
                auth=self.auth, 
                verify=False,
                timeout=Config.REQUEST_TIMEOUT
            )
            duration = time.time() - start_time
            if res.status_code == 200:
                self.log(f"Embedding received successfully in {duration:.2f}s")
                return res.json().get("embedding", [])
            else:
                self.log(f"Ollama returned status {res.status_code} in {duration:.2f}s: {res.text}")
        except requests.exceptions.ConnectionError as e:
            duration = time.time() - start_time
            self.log(f"Connection error after {duration:.2f}s: {str(e)}")
            # If it's a specific ConnectionResetError (10054), it might be server-side timeout/kill
            if "10054" in str(e) or "ConnectionResetError" in str(e):
                 self.log("Server forcibly closed connection. This often indicates a server-side timeout (e.g. proxy/load balancer) or crash.")
            raise # Re-raise to trigger retry
        except Exception as e:
            duration = time.time() - start_time
            self.log(f"Ollama embedding error after {duration:.2f}s: {str(e)}")
            raise
        return None

    @retry(stop=stop_after_attempt(Config.OLLAMA_RETRIES), wait=wait_exponential(multiplier=1, min=4, max=10))
    def _generate_answer_ollama(self, query, context):
        prompt = f"""[SYSTEM: UNIVERSAL HIGH-FIDELITY INTELLIGENT AUDITOR]
You are the primary Intelligence Engine for 'One Global Innovation'. 
Your mission is to provide surgical, fact-grounded, and ultra-accurate responses.
Absolute precision on proper nouns (Names, IDs, Organization names) is mandatory.

### AUDIT PROTOCOLS:
1. **DEEP SUMMARY MODE**:
    - If the user asks for a 'summary' or 'overview':
    - Provide an exhaustive, categorized analysis (e.g., PARTIES, FINANCIALS, OBLIGATIONS, TIMELINES).
    - Capture EVERY important metric, RSM code, and specific clause mentioned in the context.
    - Do NOT generalize. If the context has 10 points, the summary must reflect all 10.
2. **ENTITY INTEGRITY**:
    - Meticulously verify Names and IDs. Look at every character.
    - If a name is 'Anya Kumar Singh', do NOT write 'Arjun' or 'Anand'. 
    - Cross-reference multiple chunks to ensure names are consistent.
3. **PINPOINT ACCURACY**:
    - For specific details (Phone, ID, Date), extraction must be verbatim from the OCR text.
4. **CONTEXT SYNCHRONIZATION**:
    - Use the provided context ONLY. Never invent details.
    - If a detail like 'Sales Total' is missing, explicitly state "Sales Total not found in context".

### DATA CONTEXT:
{context}

### USER QUERY: 
{query}

### FINAL INTELLIGENT RESPONSE (Categorized & Exhaustive):"""
        payload = {
            "model": Config.OLLAMA_LLM_MODEL, 
            "prompt": prompt, 
            "stream": False,
            "options": {
                "num_ctx": Config.OLLAMA_NUM_CTX,
                "temperature": Config.OLLAMA_TEMP,
                "seed": 42
            }
        }
        try:
            res = requests.post(
                f"{self.host}/api/generate", 
                json=payload, 
                auth=self.auth, 
                verify=False,
                timeout=Config.REQUEST_TIMEOUT
            )
            if res.status_code == 200:
                return res.json().get("response", "Error generating answer.")
        except Exception as e:
            self.log(f"Ollama generation error: {str(e)}")
        return "Error from Ollama server."


