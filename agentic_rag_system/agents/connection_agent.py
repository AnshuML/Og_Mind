import os
import datetime
import chromadb
from agents.base_agent import BaseAgent
from config import Config


class ConnectionAgent(BaseAgent):
    """
    Generic Connection Agent that supports multiple database types:
      - "vector"   : ChromaDB (default, used in this project)
      - "sqlite"   : SQLite via SQLAlchemy
      - "postgres" : PostgreSQL via SQLAlchemy
      - "mysql"    : MySQL via SQLAlchemy
      - "auto"     : Auto-detect based on db_path
    """

    def __init__(self):
        super().__init__(name="ConnectionAgent")

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def run(self, db_config: dict = None):
        """
        Verifies connection to a database.

        db_config (optional dict):
            {
                "path": "<path or connection URL>",
                "type": "vector" | "sqlite" | "postgres" | "mysql" | "auto"
            }

        Falls back to Config.VECTOR_DB_DIR with type="vector" if not provided.
        """
        if db_config is None:
            db_config = {"path": Config.VECTOR_DB_DIR, "type": "vector"}

        db_path = db_config.get("path", Config.VECTOR_DB_DIR)
        db_type = db_config.get("type", "auto")

        # Auto-detect type from path
        if db_type == "auto":
            db_type = self._detect_type(db_path)

        self.log(f"DB type detected/selected: {db_type} | Path: {db_path}")

        if db_type == "vector":
            return self._connect_vector(db_path)
        else:
            return self._connect_sql(db_path, db_type)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _detect_type(self, db_path: str) -> str:
        """Auto-detect DB type from the path string."""
        p = db_path.lower()
        if "postgresql" in p or "postgres" in p:
            return "postgres"
        if "mysql" in p:
            return "mysql"
        if p.endswith(".db") or p.endswith(".sqlite") or "sqlite" in p:
            return "sqlite"
        # Default: treat directory paths as vector DB
        return "vector"

    def _connect_vector(self, db_path: str) -> str:
        """Connect to ChromaDB and return a success message with readable timestamp."""
        try:
            self.log(f"Attempting to connect to Vector DB at: {db_path}")

            if not os.path.exists(db_path):
                self.log(f"Directory not found — ChromaDB will create it at: {db_path}")

            client = chromadb.PersistentClient(path=db_path)
            heartbeat_ns = client.heartbeat()  # nanoseconds since Unix epoch

            # Convert nanoseconds → readable datetime
            heartbeat_dt = datetime.datetime.fromtimestamp(heartbeat_ns / 1_000_000_000)
            readable_time = heartbeat_dt.strftime("%Y-%m-%d %H:%M:%S")

            collections = client.list_collections()
            collection_count = len(collections)

            message = (
                f"Successfully connected to Vector DB (ChromaDB) at '{db_path}'. "
                f"Connected at: {readable_time} | "
                f"Collections found: {collection_count}"
            )
            self.log(message)
            del client  # Release file lock (important on Windows)
            return message

        except Exception as e:
            error_msg = f"Failed to connect to Vector DB: {str(e)}"
            self.log(error_msg)
            return error_msg

    def _connect_sql(self, db_path: str, db_type: str) -> str:
        """Connect to a SQL database using SQLAlchemy."""
        try:
            from sqlalchemy import create_engine, text

            # Build connection URL if a raw file path is given
            if db_type == "sqlite" and not db_path.startswith("sqlite"):
                url = f"sqlite:///{db_path}"
            elif db_type == "postgres" and not db_path.startswith("postgresql"):
                url = f"postgresql://{db_path}"
            elif db_type == "mysql" and not db_path.startswith("mysql"):
                url = f"mysql+pymysql://{db_path}"
            else:
                url = db_path  # Already a full URL

            self.log(f"Attempting to connect to {db_type.upper()} DB...")
            engine = create_engine(url)

            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))

            connected_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            message = (
                f"Successfully connected to {db_type.upper()} DB at '{db_path}'. "
                f"Connected at: {connected_at}"
            )
            self.log(message)
            engine.dispose()
            return message

        except Exception as e:
            error_msg = f"Failed to connect to {db_type.upper()} DB: {str(e)}"
            self.log(error_msg)
            return error_msg
