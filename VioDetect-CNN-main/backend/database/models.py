from dataclasses import dataclass, asdict
from typing import Dict, Any

@dataclass
class Detection:
    id: int
    filename: str
    primary_prediction: str
    detected_category: str
    confidence_score: float
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        """Converts the dataclass instance to a dictionary representation."""
        return asdict(self)
