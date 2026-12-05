"""Class groups used for group accuracy, the hierarchical head and the app's group fallback.

Theft = Stealing/Shoplifting/Burglary/Robbery, Violence = Fighting/Assault/Abuse, Fire = Arson/Explosion;
every other class (incl. NormalVideos) is its own group -- as in docs/v3_phase3_results.md.
"""
from typing import Dict, List

from utils.constants import CLASS_NAMES

GROUPS: Dict[str, List[str]] = {"Theft": ["Stealing", "Shoplifting", "Burglary", "Robbery"],
                                "Violence": ["Fighting", "Assault", "Abuse"],
                                "Fire": ["Arson", "Explosion"]}
GROUP_OF: Dict[str, str] = {c: g for g, cs in GROUPS.items() for c in cs}
GROUP_NAMES: List[str] = list(GROUPS) + [c for c in CLASS_NAMES if c not in GROUP_OF]
# class index -> group index
CLASS_TO_GROUP: List[int] = [GROUP_NAMES.index(GROUP_OF.get(c, c)) for c in CLASS_NAMES]


def group(c: str) -> str:
    return GROUP_OF.get(c, c)
