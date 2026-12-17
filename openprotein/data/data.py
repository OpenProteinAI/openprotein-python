import builtins
from collections.abc import Sequence
from functools import cached_property

import pandas as pd

from openprotein._deprecation import warn_deprecated
from openprotein.base import APISession

from . import assaydataset
from .assaydataset import AssayDataset
from .msa import msa as stored_msa
from .prompts import prompts as stored_prompts

__all__ = ["DataAPI"]


class DataAPI:
    """Stored data: assays, MSAs and prompts, each through its class.

    Each class uploads with ``create``, lists with ``list`` and loads with
    ``id=``.

    Attributes
    ----------
    Assay : type[Assay]
        Sequences and their measurements, which predictors train on.
    MSA : type[MSA]
        Stored multiple sequence alignments.
    Prompt : type[Prompt]
        Stored prompts, one FASTA file per replicate.

    Examples
    --------
    >>> assay = session.data.Assay.create(table, "stability")
    >>> assay = session.data.Assay(id=assay.id)
    >>> session.data.MSA.list()
    >>> session.data.Prompt(id=prompt_id)
    """

    def __init__(self, session: APISession):
        self.session = session

    @cached_property
    def Assay(self) -> type[assaydataset.Assay]:
        """Assays: ``Assay.create`` uploads, ``Assay.list`` lists, ``Assay(id=...)`` loads."""
        return assaydataset.Assay._bind(self.session)

    @cached_property
    def MSA(self) -> type[stored_msa.MSA]:
        """Stored MSAs: ``MSA.create`` uploads, ``MSA.list`` lists, ``MSA(id=...)`` loads."""
        return stored_msa.MSA._bind(self.session)

    @cached_property
    def Prompt(self) -> type[stored_prompts.Prompt]:
        """Stored prompts: ``Prompt.create`` uploads, ``Prompt.list`` lists, ``Prompt(id=...)`` loads."""
        return stored_prompts.Prompt._bind(self.session)

    def list(
        self, limit: int | None = None, offset: int | None = None
    ) -> builtins.list[AssayDataset]:
        """
        List the caller's assays.

        .. deprecated:: 0.18.0
            Use ``session.data.Assay.list``.

        Parameters
        ----------
        limit : int, optional
            Limit the number of assays to return.
        offset : int, optional
            Offset of assays to retrieve. Useful with limit.

        Returns
        -------
        List[AssayDataset]
            The assays from every page.
        """
        warn_deprecated(
            "session.data.list",
            "`session.data.Assay.list`",
            since="0.18.0",
            removed_in="0.19.0",
        )
        return builtins.list(self.Assay.list(limit=limit, offset=offset))

    def create(
        self,
        table: pd.DataFrame,
        name: str,
        description: str | None = None,
        metadata_columns: Sequence[str] | None = None,
    ) -> AssayDataset:
        """
        Create a new assay dataset.

        .. deprecated:: 0.18.0
            Use ``session.data.Assay.create``.

        Parameters
        ----------
        table : pd.DataFrame
            Non-empty DataFrame with a ``sequence`` column and measurement columns.
            Column names are converted to lowercase on the supplied DataFrame.
        name : str
            Name of the assay dataset.
        description : str, optional
            Description of the assay dataset, by default None.
        metadata_columns : Sequence[str], optional
            Columns of free text, such as notes, kept per row as metadata.
            They are not measurements and cannot be used to train models.

        Returns
        -------
        AssayDataset
            Created assay dataset.

        Examples
        --------
        >>> table = pd.DataFrame({"sequence": ["ACDE"], "activity": [1.2],
        ...                       "notes": ["reference"]})
        >>> assay = session.data.create(table, "example", metadata_columns=["notes"])
        """
        warn_deprecated(
            "session.data.create",
            "`session.data.Assay.create`",
            since="0.18.0",
            removed_in="0.19.0",
        )
        return self.Assay.create(
            table, name, description=description, metadata_columns=metadata_columns
        )

    def get(self, assay_id: str, verbose: bool = False) -> AssayDataset:
        """
        Get an assay dataset by its ID.

        .. deprecated:: 0.18.0
            Use ``session.data.Assay(id=...)``.

        Parameters
        ----------
        assay_id : str
            ID of the assay dataset.

        Returns
        -------
        AssayDataset
            Assay dataset with the specified ID.
        """
        warn_deprecated(
            "session.data.get",
            "`session.data.Assay(id=...)`",
            since="0.18.0",
            removed_in="0.19.0",
        )
        return self.Assay(id=assay_id)

    def load_assay(self, assay_id: str, verbose: bool = False) -> AssayDataset:
        """
        Get an assay dataset by its ID.

        .. deprecated:: 0.18.0
            Use ``session.data.Assay(id=...)``.
        """
        warn_deprecated(
            "session.data.load_assay",
            "`session.data.Assay(id=...)`",
            since="0.18.0",
            removed_in="0.19.0",
        )
        return self.Assay(id=assay_id)
