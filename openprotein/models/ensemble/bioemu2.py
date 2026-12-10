"""BioEmu2."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from openprotein import _deprecation
from openprotein.jobs import futures

from . import _inputs
from .base import StructureEnsemblePredictionModel

if TYPE_CHECKING:
    from openprotein.align import MSAFuture
    from openprotein.data.msa import MSA
    from openprotein.molecules import Protein

__all__ = ["BioEmu2", "BioEmu2Input"]


@dataclass(frozen=True)
class BioEmu2Input:
    """One BioEmu2 ensemble: a protein chain and, optionally, its MSA.

    Attributes
    ----------
    sequence : Protein, str or bytes
        The protein chain to sample.
    msa : str, MSAFuture, MSA or None
        An MSA whose query is ``sequence``. ``None`` or
        ``Protein.single_sequence_mode`` samples from the sequence alone.
    """

    sequence: "Protein | str | bytes"
    msa: "str | MSAFuture | MSA | type[Protein.NullMSA] | None"


class BioEmu2(StructureEnsemblePredictionModel):
    """BioEmu2 samples protein ensembles from a sequence and, optionally, its MSA.

    Its checkpoint is ``bioemu2``.
    """

    Input = BioEmu2Input
    _default_id = "bioemu2"

    def sample(
        self,
        inputs: Sequence[BioEmu2Input],
        num_samples: int = 1,
        mode: Literal["structure", "equilibrium"] = "equilibrium",
        num_steps: int = 200,
        step_scale: float | None = None,
        constraints: list[dict[str, Any]] | None = None,
        allow_msa_seed_mismatch: bool = False,
        random_seed: int | None = None,
        n_samples: int | None = None,
    ) -> futures.StructurePredictionFuture:
        """Sample one ensemble per input.

        Parameters
        ----------
        inputs : sequence of BioEmu2Input
            One entry per ensemble.
        num_samples : int
            Conformations to sample per input.
        mode : {"equilibrium", "structure"}
            ``equilibrium`` samples the approximate equilibrium ensemble;
            ``structure`` predicts a single folded structure.
        num_steps : int
            Denoising steps per sample, at least 2.
        step_scale : float or None
            Diffusion step scale. ``None`` uses the mode's default, 1.0 for
            ``equilibrium`` and 1.5 for ``structure``.
        constraints : list of dict or None
            Contacts and bonds in Boltz's shapes, such as
            ``{"contact": {"token1": ["A", 10], "token2": ["A", 42]}}``. Each
            applies to every input, so every input's chain ``A`` must have the
            residues and atoms it names.
        allow_msa_seed_mismatch : bool
            Sample a sequence against an MSA whose query has the same length
            but differs, such as a point mutant against its wild-type MSA.
        random_seed : int or None
            Random seed. ``None`` lets the model pick its own, so every call
            is a fresh sample.
        n_samples : int or None
            Conformations to sample per input.

            .. deprecated:: 0.21.0
                Use ``num_samples``.

        Returns
        -------
        StructurePredictionFuture
            One ensemble per input, in input order.

        Examples
        --------
        One protein with its MSA:

        >>> bioemu2 = session.models.bioemu2
        >>> future = bioemu2.sample(
        ...     [bioemu2.Input(sequence=sequence, msa=msa)],
        ...     num_samples=10,
        ... )
        >>> ensembles = future.get()

        Several proteins without an MSA:

        >>> future = bioemu2.sample(
        ...     [bioemu2.Input(sequence=s, msa=None) for s in sequences],
        ...     num_samples=10,
        ... )
        """
        if n_samples is not None:
            _deprecation.warn_deprecated(
                "BioEmu2.sample(n_samples=...)",
                "`num_samples`",
                since="0.21.0",
                removed_in="0.22.0",
            )
            num_samples = n_samples
        complexes = [
            _inputs.protein_complex(
                _inputs.sequence_text(entry.sequence, f"inputs[{i}].sequence"),
                _inputs.msa_id(entry.msa, f"inputs[{i}].msa", required=False),
                takes_msa=True,
            )
            for i, entry in enumerate(_inputs.input_list(inputs, BioEmu2Input))
        ]
        return self._sample(
            complexes=complexes,
            num_samples=num_samples,
            mode=mode,
            num_steps=num_steps,
            step_scale=step_scale,
            constraints=constraints,
            allow_msa_seed_mismatch=allow_msa_seed_mismatch,
            random_seed=random_seed,
        )
