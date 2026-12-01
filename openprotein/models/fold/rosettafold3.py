"""RosettaFold-3."""

from typing import Any

from openprotein.jobs import futures

from .base import StructurePredictionModel

__all__ = ["RosettaFold3"]


class RosettaFold3(StructurePredictionModel):
    """RosettaFold-3, an all-atom structure prediction model.

    It predicts protein and ligand complexes; DNA and RNA chains are left out
    with a warning. Its checkpoint is ``rosettafold-3``.
    """

    _default_id = "rosettafold-3"

    def fold(
        self,
        complexes: Any,
        *,
        num_samples: int = 1,
        num_steps: int = 50,
        num_recycles: int = 10,
        random_seed: int | None = None,
        allow_msa_seed_mismatch: bool = False,
        **params: Any,
    ) -> futures.StructurePredictionFuture:
        """Predict structures of complexes (``batch/structures``).

        Parameters
        ----------
        complexes : str, bytes, Protein, Complex, list of these, or MSAFuture
            Complexes to fold, one structure set per list entry.
        num_samples : int
            Structures to sample per complex, from 1 to 20.
        num_steps : int
            Diffusion sampling steps, at least 1.
        num_recycles : int
            Recycling steps, at least 1.
        random_seed : int or None
            Random seed, from 1 to 2**31 - 1. ``None`` draws a fresh one.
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
            allow_msa_seed_mismatch=allow_msa_seed_mismatch,
            **params,
        )
