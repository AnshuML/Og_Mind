import os
import time
from agents.base_agent import BaseAgent

class MetadataAgent(BaseAgent):
    def __init__(self):
        super().__init__("MetadataAgent")

    def run(self, data: list):
        self.log(f"Enriching metadata for {len(data)} documents.")
        enriched_data = []
        for item in data:
            source = item.get('source')
            content = item.get('content', "")
            
            # File-level metadata
            metadata = {}
            if source and os.path.exists(source):
                file_stats = os.stat(source)
                metadata.update({
                    "filename": os.path.basename(source),
                    "file_extension": os.path.splitext(source)[1].lower(),
                    "file_size_kb": round(file_stats.st_size / 1024, 2),
                    "last_modified": time.ctime(file_stats.st_mtime),
                })
            
            # Content-level metadata
            word_count = len(content.split())
            metadata.update({
                "word_count": word_count,
                "reading_time_min": round(word_count / 200, 2), # Avg 200 wpm
                "source": source
            })
            
            item['metadata'] = metadata
            enriched_data.append(item)
            
        return enriched_data
