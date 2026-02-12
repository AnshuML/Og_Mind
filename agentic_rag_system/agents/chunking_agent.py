from agents.base_agent import BaseAgent
from config import Config
from langchain_text_splitters import RecursiveCharacterTextSplitter

class ChunkingAgent(BaseAgent):
    def __init__(self):
        super().__init__("ChunkingAgent")
        self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            model_name="gpt-4", # Common tokenizer model
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )

    def run(self, processed_data: list):
        all_chunks = []
        for item in processed_data:
            chunks = self.splitter.split_text(item['content'])
            for chunk in chunks:
                all_chunks.append({
                    "source": item['source'],
                    "chunk": chunk,
                    "metadata": item['metadata']
                })
        self.log(f"Created {len(all_chunks)} chunks.")
        return all_chunks

