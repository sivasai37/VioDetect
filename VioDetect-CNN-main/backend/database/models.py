from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional

@dataclass
class Detection:
    id: int
    filename: str
    primary_prediction: str
    detected_category: str
    confidence_score: float
    timestamp: str
    # v3 columns (Phase 7.4); None for rows written by the old CNN app
    mode: Optional[str] = None
    model_version: Optional[str] = None
    decision_tier: Optional[str] = None
    group_label: Optional[str] = None
    top3_json: Optional[str] = None
    timeline_json: Optional[str] = None
    duration_s: Optional[float] = None
    processing_s: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Converts the dataclass instance to a dictionary representation."""
        return asdict(self)
