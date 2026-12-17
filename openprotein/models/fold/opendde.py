"""OpenDDE."""

from collections.abc import Sequence
from typing import Any

from openprotein.jobs import futures
from openprotein.molecules import Complex, Protein

from .base import StructurePredictionModel

__all__ = ["OpenDDE"]


class OpenDDE(StructurePredictionModel):
    """OpenDDE, an all-atom co-folding model.

    It predicts protein, DNA, RNA, ligand and ion complexes. Its checkpoints are
    ``opendde``, the default, and ``opendde-abag``, for antibody-antigen complexes.
    """

    _default_id = "opendde"

    def fold(
        self,
        complexes: Any,
        *,
        num_samples: int = 1,
        num_steps: int = 200,
        num_recycles: int = 10,
        random_seed: int | None = None,
        templates: Sequence[Protein | Complex | Any] | None = None,
        allow_msa_seed_mismatch: bool = False,
        **params: Any,
    ) -> futures.StructurePredictionFuture:
        """Predict structures of complexes (``batch/structures``).

        Parameters
        ----------
        complexes : str, bytes, Protein, Complex, list of these, or MSAFuture
            Complexes to fold, one structure set per list entry.
        num_samples : int
            Structures to sample per complex, at least 1.
        num_steps : int
            Diffusion sampling steps, at least 1.
        num_recycles : int
            Recycling steps, at least 1.
        random_seed : int or None
            Random seed, from 0 to 2**31 - 1. ``None`` draws a fresh one.
        templates : sequence of Protein, Complex or Template, or None
            mmCIF structures to template protein chains on, at most 4 per
            protein entity (copies of an entity share the limit). Templated
            chains need at least 6 residues.
        allow_msa_seed_mismatch : bool
            Fold a protein against an MSA built for a different sequence of
            the same length, such as a point mutant against its wild-type MSA.
        **params
            Other params of the model's ``batch/structures`` method, sent as
            given.

        Returns
        -------
        StructurePredictionFuture
            One structure set per complex, in input order.
        """
        return super().fold(
            complexes,
            num_samples=num_samples,
            num_steps=num_steps,
            num_recycles=num_recycles,
            random_seed=random_seed,
            templates=templates,
            allow_msa_seed_mismatch=allow_msa_seed_mismatch,
            **params,
        )
