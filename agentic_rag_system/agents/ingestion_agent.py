import os
import hashlib
import json
from typing import Any
from agents.base_agent import BaseAgent
from config import Config


# State file stored inside the vector DB directory
STATE_FILE = os.path.join(Config.VECTOR_DB_DIR, "ingestion_state.json")


class IngestionAgent(BaseAgent):
    def __init__(self):
        super().__init__("IngestionAgent")
        self.supported_extensions = {
            ".pdf", ".docx", ".doc", ".txt", ".csv", ".xlsx", ".xls",
            ".pptx", ".ppt", ".jpg", ".jpeg", ".png", ".json", ".md", ".html"
        }

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def run(self, payload: Any, force: bool = False, save_state: bool = True):
        """
        Route to the correct source and return files to process.
        """
        # Support both legacy path and new payload object
        if isinstance(payload, str):
            source_type = "local"
            input_path = payload
        else:
            # Assuming payload is a PayloadDetails or dict from PayloadDetails
            source_type = getattr(payload, 'source_type', 'local')
            input_path = getattr(payload, 'input_dir', '')

        self.log(f"Starting ingestion from source type: {source_type}")

        all_files = []
        if source_type == "local":
            all_files = self._handle_local(input_path)
        elif source_type == "s3":
            all_files = self._handle_s3(payload)
        elif source_type == "gdrive":
            all_files = self._handle_gdrive(payload)
        else:
            self.log(f"Error: Unsupported source type '{source_type}'")
            return []

        if not all_files:
            return []

        # Load previously processed file hashes
        state = {} if force else self._load_state()
        files_to_process = []
        updated_state = dict(state)

        for filepath in all_files:
            file_hash = self._get_file_hash(filepath)
            prev_hash = state.get(filepath)

            if prev_hash is None:
                self.log(f"[NEW]     {os.path.basename(filepath)}")
                files_to_process.append(filepath)
                updated_state[filepath] = file_hash
            elif prev_hash != file_hash:
                self.log(f"[CHANGED] {os.path.basename(filepath)}")
                files_to_process.append(filepath)
                updated_state[filepath] = file_hash
            else:
                self.log(f"[SKIP]    {os.path.basename(filepath)}")

        if save_state:
            self._save_state(updated_state)

        return files_to_process

    def _handle_local(self, input_dir):
        """
        Supports:
        - A single file path (str)
        - A single folder path (str)
        - A comma-separated list of paths (str): "path1, path2, path3"
        - A Python list of paths (List[str])
        """
        # Normalize to list
        if isinstance(input_dir, list):
            paths = input_dir
        elif isinstance(input_dir, str) and ',' in input_dir:
            # Comma-separated string → split into list
            paths = [p.strip().strip('"').strip("'") for p in input_dir.split(',')]
        else:
            paths = [input_dir]

        all_files = []
        for path in paths:
            path = path.strip().strip('"').strip("'")
            if not path:
                continue
            if not os.path.exists(path):
                self.log(f"Warning: Path '{path}' does not exist. Skipping.")
                continue
            if os.path.isfile(path):
                ext = os.path.splitext(path)[1].lower()
                if ext in self.supported_extensions:
                    all_files.append(path)
                else:
                    self.log(f"Warning: File type '{ext}' is not supported. Skipping '{path}'.")
            elif os.path.isdir(path):
                all_files.extend(self._discover_files(path))

        # Deduplicate while preserving order
        seen = set()
        unique_files = []
        for f in all_files:
            if f not in seen:
                seen.add(f)
                unique_files.append(f)

        self.log(f"Total files discovered: {len(unique_files)}")
        return unique_files

    def _handle_s3(self, payload):
        self.log(f"Fetching from S3 bucket: {getattr(payload, 's3_bucket', 'N/A')}")
        # Stub for S3 implementation using boto3
        # In a real scenario, this would download files to a temp directory
        self.log("S3 integration ACTIVE (Simulation Mode)")
        return []

    def _handle_gdrive(self, payload):
        self.log(f"Fetching from Google Drive Folder: {getattr(payload, 'gdrive_folder_id', 'N/A')}")
        # Stub for Google Drive implementation
        self.log("Google Drive integration ACTIVE (Simulation Mode)")
        return []

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _discover_files(self, input_dir: str) -> list:
        """Walk directory and collect all supported files."""
        discovered = []
        for root, _, files in os.walk(input_dir):
            for file in files:
                if file.startswith("~$"):
                    continue
                ext = os.path.splitext(file)[1].lower()
                if ext in self.supported_extensions:
                    discovered.append(os.path.join(root, file))
        return discovered

    def _get_file_hash(self, filepath: str) -> str:
        """Compute MD5 hash of a file's contents."""
        hasher = hashlib.md5()
        try:
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    hasher.update(chunk)
        except Exception as e:
            self.log(f"Warning: Could not hash {filepath}: {e}")
        return hasher.hexdigest()

    def _load_state(self) -> dict:
        """Load ingestion state from JSON file."""
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                self.log(f"Warning: Could not load state file: {e}")
        return {}

    def _save_state(self, state: dict):
        """Save ingestion state to JSON file."""
        try:
            os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
        except Exception as e:
            self.log(f"Warning: Could not save state file: {e}")
