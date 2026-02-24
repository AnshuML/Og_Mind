import os
import shutil
from config import Config

def clear_database():
    db_path = Config.VECTOR_DB_DIR
    if os.path.exists(db_path):
        print(f"Clearing Vector DB at: {db_path}...")
        try:
            shutil.rmtree(db_path)
            print("✓ Database cleared successfully.")
        except Exception as e:
            print(f"Error clearing database: {e}")
    else:
        print(f"No database found at {db_path} to clear.")

    # Also clear state file if it exists separately
    state_file = os.path.join(Config.VECTOR_DB_DIR, "ingestion_state.json")
    if os.path.exists(state_file):
        os.remove(state_file)

if __name__ == "__main__":
    clear_database()
