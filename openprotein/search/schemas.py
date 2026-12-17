"""Schemas for the search API."""

from typing import Literal

from openprotein.data.msa.schemas import MsaMode, PairMode
from openprotein.jobs import Job

__all__ = ["MsaMode", "PairMode", "SearchJob"]


class SearchJob(Job):
    """A homology search job."""

    job_type: Literal["/search/mmseqs2"]
