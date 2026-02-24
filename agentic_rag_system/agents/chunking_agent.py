from agents.base_agent import BaseAgent
from config import Config
class SimpleRecursiveTextSplitter:
    """Lightweight text splitter to avoid heavy imports (Transformers/Torch)"""
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", " ", ""]

    def split_text(self, text: str):
        final_chunks = []
        if not text:
            return []
            
        # Initial invalid chunk
        current_chunk = []
        current_len = 0
        
        # Split by the largest separator first
        # Simplified: Just splitting by newline for now to keep it robust but simple
        # For a production system without langchain, we can iterate separators
        
        # Very simple recursive strategy:
        return self._recursive_split(text, self.separators)

    def _recursive_split(self, text, separators):
        final_chunks = []
        separator = separators[-1] # Default fallback
        
        # Find the best separator that works
        for sep in separators:
            if sep == "":
                separator = ""
                break
            if sep in text:
                separator = sep
                break
                
        # Split
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text) # Character split if no separators found

        good_splits = []
        for s in splits:
            if len(s) < self.chunk_size:
                good_splits.append(s)
            else:
                if len(separators) > 1:
                    # Recurse
                    good_splits.extend(self._recursive_split(s, separators[separators.index(separator)+1:]))
                else:
                    # Force split
                    good_splits.extend([s[i:i+self.chunk_size] for i in range(0, len(s), self.chunk_size)])

        # Merge splits into chunks
        current_chunk = ""
        for s in good_splits:
            if len(current_chunk) + len(s) + len(separator) <= self.chunk_size:
                current_chunk += s + separator
            else:
                if current_chunk:
                    final_chunks.append(current_chunk.strip())
                current_chunk = s + separator
        if current_chunk:
            final_chunks.append(current_chunk.strip())
            
        return final_chunks

class ChunkingAgent(BaseAgent):
    def __init__(self):
        super().__init__("ChunkingAgent")
        # Use our lightweight splitter
        self.splitter = SimpleRecursiveTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )

    def run(self, processed_data: list):
        all_chunks = []
        
        # Debug logging to identify empty documents
        for idx, item in enumerate(processed_data):
            content_length = len(item.get('content', ''))
            source = item.get('source', 'Unknown')
            self.log(f"Document {idx+1}/{len(processed_data)}: {source} - Content length: {content_length} chars")
            
            # Skip documents with no content
            if content_length == 0:
                self.log(f"WARNING: Skipping {source} - No content extracted (likely parsing/OCR failure)")
                continue
            
            # Skip documents with very short content (likely failed extraction)
            if content_length < 10:
                self.log(f"WARNING: Skipping {source} - Content too short ({content_length} chars)")
                continue
            
            chunks = self.splitter.split_text(item['content'])
            data_summary = item['metadata'].get('data_summary', '')
            
            self.log(f"Split {source} into {len(chunks)} chunks")
            
            for chunk in chunks:
                final_chunk_text = chunk
                
                # --- Context Injection ---
                # Prepend source metadata to EVERY chunk to ensure strict grounding
                # Format: [Source: filename.ext | Type: pdf] ... content ...
                
                filename = item['metadata'].get('filename', 'Unknown')
                file_type = item['metadata'].get('file_type', 'Result')
                
                context_header = f"[Source: {filename} | Type: {file_type}]"
                
                # If we have a data summary (e.g. from Excel), we DON'T add it to every chunk anymore
                # to avoid diluting the embedding signal. The chunks themselves contain enough info.
                final_chunk_text = f"{context_header}\n{chunk}"
                
                all_chunks.append({
                    "source": item['source'],
                    "chunk": final_chunk_text,
                    "metadata": item['metadata']
                })
        
        self.log(f"Created {len(all_chunks)} chunks from {len(processed_data)} documents.")
        
        if len(all_chunks) == 0:
            self.log("ERROR: No chunks created! All documents had empty or insufficient content.")
            self.log("This usually indicates:")
            self.log("  1. Ollama OCR connection failures (check server connectivity)")
            self.log("  2. PDF text extraction failed and OCR fallback also failed")
            self.log("  3. Excel/CSV files had no parseable data")
        
        return all_chunks

