import re
from agents.base_agent import BaseAgent


class PreprocessingAgent(BaseAgent):
    def __init__(self):
        super().__init__("PreprocessingAgent")

    def run(self, parsed_data: list):
        processed_data = []
        skipped = 0

        for idx, item in enumerate(parsed_data):
            source = item.get('source', 'Unknown')
            original_length = len(item.get('content', ''))
            content = re.sub(r'[ \t]+', ' ', item['content']) # Clean spaces/tabs
            content = re.sub(r'\n\s*\n', '\n\n', content) # Normalize multiple newlines
            content = content.strip()
            final_length = len(content)

            self.log(f"Document {idx+1}: {source}")
            self.log(f"  Original length: {original_length} chars, After cleaning: {final_length} chars")

            # Skip completely empty documents only
            if final_length == 0:
                self.log(f"  SKIP: Document has no content after preprocessing.")
                skipped += 1
                continue

            item['content'] = content
            processed_data.append(item)

        self.log(f"Preprocessing completed — Kept: {len(processed_data)}, Skipped: {skipped}")
        return processed_data
