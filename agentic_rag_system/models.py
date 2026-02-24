from dataclasses import dataclass, field
from typing import Optional, Dict, Any

@dataclass
class PayloadDetails:
    input_dir: str
    collection_name: str
    source_type: str = "local"  # local, s3, gdrive
    db_url: Optional[str] = None
    force: bool = False
    query: Optional[str] = None
    # Cloud specific
    s3_bucket: Optional[str] = None
    s3_access_key: Optional[str] = None
    s3_secret_key: Optional[str] = None
    gdrive_folder_id: Optional[str] = None

@dataclass
class RequestPayload:
    tenant_id: str
    user_id: str
    subscription_tier: str
    initial_payload: PayloadDetails

    @classmethod
    def from_dict(cls, data: Dict[str, Any]):
        payload_data = data.get("initial_payload", {})
        details = PayloadDetails(
            input_dir=payload_data.get("input_dir", ""),
            collection_name=payload_data.get("collection_name", "default_collection"),
            source_type=payload_data.get("source_type", "local"),
            db_url=payload_data.get("db_url"),
            force=payload_data.get("force", False),
            query=payload_data.get("query"),
            s3_bucket=payload_data.get("s3_bucket"),
            s3_access_key=payload_data.get("s3_access_key"),
            s3_secret_key=payload_data.get("s3_secret_key"),
            gdrive_folder_id=payload_data.get("gdrive_folder_id")
        )
        return cls(
            tenant_id=data.get("tenant_id", "default_tenant"),
            user_id=data.get("user_id", "default_user"),
            subscription_tier=data.get("subscription_tier", "free"),
            initial_payload=details
        )
