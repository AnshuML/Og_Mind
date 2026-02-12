import re
from agents.base_agent import BaseAgent

class PreprocessingAgent(BaseAgent):
    def __init__(self):
        super().__init__("PreprocessingAgent")

    def run(self, parsed_data: list):
        processed_data = []
        for item in parsed_data:
            content = re.sub(r'\s+', ' ', item['content']).strip()
            item['content'] = content
            processed_data.append(item)
        self.log(f"Processed {len(processed_data)} documents.")
        return processed_data
