"""Make the SearchAPI class available on the package."""

from .future import MSASearchFuture
from .schemas import MsaMode, PairMode, SearchJob
from .search import MMseqs2API, SearchAPI

__all__ = [
    "MMseqs2API",
    "MSASearchFuture",
    "MsaMode",
    "PairMode",
    "SearchAPI",
    "SearchJob",
]
