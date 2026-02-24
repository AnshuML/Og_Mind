import os
import time
import requests
from agents.base_agent import BaseAgent
from config import Config

class MetadataAgent(BaseAgent):
    def __init__(self):
        super().__init__("MetadataAgent")
        self.auth = (Config.OLLAMA_USERNAME, Config.OLLAMA_PASSWORD)
        self.host = Config.OLLAMA_HOST
        self.model = Config.OLLAMA_LLM_MODEL

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _is_image_source(self, source: str) -> bool:
        if not source: return False
        ext = os.path.splitext(source)[1].lower()
        return ext in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def _extract_keywords(self, text):
        if Config.LLM_PROVIDER == "groq":
            return self._extract_keywords_groq(text)
        else:
            return self._extract_keywords_ollama(text)

    def _extract_structured_metadata(self, text):
        """Used specifically for image/document analysis to get structured JSON."""
        if Config.LLM_PROVIDER == "groq":
            return self._extract_structured_groq(text)
        return {} # Fallback or implement for others if needed

    def _extract_structured_groq(self, text):
        try:
            from groq import Groq
            import json
            client = Groq(api_key=Config.GROQ_API_KEY)
            
            prompt = """
            Analyze the following text extracted from an image/document. 
            Identify the Document Type (e.g., Aadhaar, PAN, Invoice, or 'General Image').
            Extract key specific entities into a JSON object 'extracted_text'.
            If the image showcases products or services, include a 'key_products' list.
            Provide a brief 'visual_description' based on the content.
            
            Return ONLY a valid JSON object with this structure:
            {
                "document_type": "...",
                "extracted_text": { 
                    "key_products": ["..."],
                    "other_keys": "..." 
                },
                "visual_description": "..."
            }
            
            Text to analyze:
            """ + text[:3000] # Limit context
            
            completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=Config.GROQ_LLM_MODEL,
                response_format={"type": "json_object"}
            )
            return json.loads(completion.choices[0].message.content)
        except Exception as e:
            self.log(f"Groq structured extraction failed: {e}")
            return {}

    def run(self, data: list):
        self.log(f"Enriching metadata for {len(data)} items using {self.model}...")
        enriched_data = []
        for item in data:
            # Handle both file content and chunk content
            content = item.get('chunk') or item.get('content', "")
            source = item.get('source', "")
            existing_metadata = item.get('metadata', {})
            
            # Basic stats
            metadata = existing_metadata.copy()
            if source and os.path.exists(source):
                try:
                    file_stats = os.stat(source)
                    metadata.update({
                        "filename": os.path.basename(source),
                        "file_extension": os.path.splitext(source)[1].lower(),
                        "file_size_kb": round(file_stats.st_size / 1024, 2),
                        "last_modified": time.ctime(file_stats.st_mtime),
                    })
                except Exception:
                    pass 
            
            word_count = len(content.split())
            metadata.update({
                "word_count": word_count,
                "reading_time_min": round(word_count / 200, 2),
                "source": source
            })

            # LLM-based metadata extraction
            # 1. Keywords (Generic)
            if len(content) > 50:
                keywords = self._extract_keywords(content)
                if keywords:
                    metadata["keywords"] = ", ".join(keywords) # Store as string for consistency

            # 2. Structured Data (Specific for Images/Docs)
            if self._is_image_source(source) and len(content) > 20:
                structured = self._extract_structured_metadata(content)
                if structured:
                    metadata["document_type"] = structured.get("document_type", "Unknown")
                    metadata["visual_description"] = structured.get("visual_description", "")
                    
                    # Store extracted_text as stringified JSON specifically for ChromaDB compatibility
                    # OR flatten it if preferred. Let's start with stringified to preserve structure.
                    import json
                    try:
                        extracted_text_val = structured.get("extracted_text")
                        if extracted_text_val:
                            if isinstance(extracted_text_val, (dict, list)):
                                metadata["extracted_text"] = json.dumps(extracted_text_val)
                            else:
                                metadata["extracted_text"] = str(extracted_text_val)
                    except Exception as e:
                        # Fallback if json serialization fails
                        metadata["extracted_text"] = str(structured.get("extracted_text", ""))

            item['metadata'] = metadata
            enriched_data.append(item)
        
        self.log(f"Metadata enrichment completed successfully")
        return enriched_data

    def _extract_keywords_groq(self, text):
        try:
            from groq import Groq
            client = Groq(api_key=Config.GROQ_API_KEY)
            
            prompt = f"Extract 5-10 important keywords from this text. Return ONLY the keywords separated by commas. Text: {text[:1000]}"
            
            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model=Config.GROQ_LLM_MODEL,
            )
            keywords = chat_completion.choices[0].message.content
            return [k.strip() for k in keywords.split(',')]
        except Exception as e:
            self.log(f"Groq keyword extraction failed: {e}")
            return []

    def _extract_keywords_ollama(self, text):
        max_retries = Config.OLLAMA_RETRIES
        for attempt in range(max_retries + 1):
            try:
                import requests
                response = requests.post(
                    f"{Config.OLLAMA_HOST}/api/generate",
                    json={
                        "model": Config.METADATA_MODEL,
                        "prompt": f"Extract 5-10 important keywords from this text. Return ONLY the keywords separated by commas. Text: {text[:1000]}",
                        "stream": False,
                        "options": {"num_ctx": Config.OLLAMA_NUM_CTX}
                    },
                    auth=self.auth,
                    timeout=30,
                    verify=False
                )
                if response.status_code == 200:
                    keywords = response.json()['response']
                    return [k.strip() for k in keywords.split(',')]
                elif response.status_code in (500, 504, 10054) and attempt < max_retries:
                    self.log(f"Ollama error {response.status_code}, retrying ({attempt+1}/{max_retries})...")
                    time.sleep(2 * (attempt + 1))
                else:
                    return []
            except (requests.exceptions.RequestException, ConnectionResetError) as e:
                if attempt < max_retries:
                    self.log(f"Ollama keyword extraction failed: {e}, retrying ({attempt+1}/{max_retries})...")
                    time.sleep(2 * (attempt + 1))
                else:
                    self.log(f"Ollama keyword extraction failed after {max_retries} attempts: {e}")
                    return []
        return []
