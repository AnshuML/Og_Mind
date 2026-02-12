from abc import ABC, abstractmethod
import structlog

class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name
        self.logger = structlog.get_logger(agent=name)

    @abstractmethod
    def run(self, input_data):
        pass

    def log(self, message: str, **kwargs):
        self.logger.info(message, **kwargs)
