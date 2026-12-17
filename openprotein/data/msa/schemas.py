from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from openprotein.jobs.schemas import JobStatus

__all__ = ["MSADownloadFormat", "MSAFormat", "MSAMetadata", "MsaMode", "PairMode"]


MSAFormat = Literal["a2m", "a3m", "csv", "fasta", "sto"]
MSADownloadFormat = Literal["a2m", "a3m", "csv", "fasta", "sto", "parquet"]


class MsaMode(str, Enum):
    """
    Databases used to build the MSA (colabfold ``--msa-mode``).

    Attributes
    ----------
    MMSEQS2_UNIREF_ENV : str
        Search UniRef and the environmental database.
    MMSEQS2_UNIREF_ENV_ENVPAIR : str
        Search UniRef and the environmental database, pairing hits across chains.
    MMSEQS2_UNIREF : str
        Search UniRef only.
    SINGLE_SEQUENCE : str
        Skip the search; the MSA is the query sequence alone.
    """

    MMSEQS2_UNIREF_ENV = "mmseqs2_uniref_env"
    MMSEQS2_UNIREF_ENV_ENVPAIR = "mmseqs2_uniref_env_envpair"
    MMSEQS2_UNIREF = "mmseqs2_uniref"
    SINGLE_SEQUENCE = "single_sequence"


class PairMode(str, Enum):
    """
    Cross-chain pairing strategy for a complex (multi-chain) MSA search.

    Has no effect on a single-chain query.

    Attributes
    ----------
    UNPAIRED : str
        Search each chain independently.
    PAIRED : str
        Keep only cross-chain paired hits.
    UNPAIRED_PAIRED : str
        Return both paired and unpaired hits.
    """

    UNPAIRED = "unpaired"
    PAIRED = "paired"
    UNPAIRED_PAIRED = "unpaired_paired"


class MSAMetadata(BaseModel):
    """Metadata for one stored MSA (never carries the sequence body).

    A search row has no uploaded original, so its ``msa_hash`` and
    ``original_filename`` are ``None``. Until its job produces it, a row has a
    ``status`` other than ``SUCCESS`` and no stats.
    """

    msa_id: str
    status: JobStatus = JobStatus.SUCCESS
    job_id: str | None = None
    msa_hash: str | None = None
    name: str | None = None
    description: str | None = None
    tags: list[str] = Field(default_factory=list)
    project_uuid: str | None = None
    source_format: MSAFormat | None = None
    num_sequences: int | None = None
    num_match_columns: int | None = None
    has_insertions: bool | None = None
    original_filename: str | None = None
    digest: str | None = None
    created_at: datetime
    updated_at: datetime
