"""Gibbs."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from openprotein.jobs import futures

from . import _inputs
from .base import StructureEnsemblePredictionModel

if TYPE_CHECKING:
    from openprotein.data.prompts.prompts import Prompt as StoredPrompt
    from openprotein.fold.future import FoldResultFuture
    from openprotein.molecules import Complex, Protein, Structure
    from openprotein.prompt import Prompt

__all__ = ["Gibbs", "GibbsInput"]


@dataclass(frozen=True)
class GibbsInput:
    """One Gibbs ensemble: a reference structure and the prompt it samples with.

    Attributes
    ----------
    reference_structure : str, bytes, Protein, Complex, Structure, StructurePredictionFuture or FoldResultFuture
        PDB or mmCIF text, a protein-only molecule, or a structure prediction
        of one structure, given as its future or job id. A reference may hold
        several protein chains.
    prompt : str, Prompt or StoredPrompt
        The PoET-2 prompt the ensemble is conditioned on, or its id.
    constraint : str, bytes, Protein, Complex, Structure or None
        Part of the reference held fixed while the rest is sampled.
    temperature : int or None
        Temperature in Kelvin for this ensemble. ``None`` uses the call's.
    """

    reference_structure: "str | bytes | Protein | Complex | Structure | futures.StructurePredictionFuture | FoldResultFuture"
    prompt: "str | Prompt | StoredPrompt"
    constraint: "str | bytes | Protein | Complex | Structure | None" = None
    temperature: int | None = None


class Gibbs(StructureEnsemblePredictionModel):
    """Gibbs samples protein ensembles around reference structures.

    Each ensemble starts from a reference and a PoET-2 prompt. A constraint
    holds part of the reference fixed, and a temperature overrides the call's
    for one ensemble. A reference may hold several protein chains. Its
    checkpoint is ``gibbs``.
    """

    Input = GibbsInput
    _default_id = "gibbs"

    def sample(
        self,
        inputs: Sequence[GibbsInput],
        num_samples: int = 1,
        temperature: int = 300,
        random_seed: int | None = None,
    ) -> futures.StructurePredictionFuture:
        """Sample one ensemble per input.

        Parameters
        ----------
        inputs : sequence of GibbsInput
            One entry per ensemble.
        num_samples : int
            Conformations to sample per input.
        temperature : int
            Sampling temperature in Kelvin, for inputs that set none.
        random_seed : int or None
            Random seed. Gibbs samples are not reproducible from it.

        Returns
        -------
        StructurePredictionFuture
            One ensemble per input, in input order.

        Examples
        --------
        A reference straight off a structure prediction, and a second one
        sampled hotter:

        >>> prompt = msa.sample_prompt(num_sequences=16)
        >>> predicted = session.models.esmfold.fold(sequence)
        >>> gibbs = session.models.gibbs
        >>> future = gibbs.sample(
        ...     [
        ...         gibbs.Input(reference_structure=predicted, prompt=prompt),
        ...         gibbs.Input(
        ...             reference_structure=reference, prompt=prompt, temperature=350
        ...         ),
        ...     ],
        ...     num_samples=10,
        ...     temperature=300,
        ... )
        >>> ensembles = future.get()

        Part of the reference held fixed while the rest is sampled:

        >>> future = gibbs.sample(
        ...     [
        ...         gibbs.Input(
        ...             reference_structure=reference, prompt=prompt, constraint=pocket
        ...         )
        ...     ]
        ... )
        """
        references = []
        for i, entry in enumerate(_inputs.input_list(inputs, GibbsInput)):
            field = f"inputs[{i}]"
            record: dict[str, Any] = {
                **_inputs.gibbs_reference(
                    entry.reference_structure, f"{field}.reference_structure"
                ),
                "prompt_id": _inputs.prompt_id(entry.prompt, f"{field}.prompt"),
            }
            if entry.constraint is not None:
                record["constraint"] = _inputs.gibbs_structure(
                    entry.constraint, f"{field}.constraint"
                )
            if entry.temperature is not None:
                record["temperature"] = entry.temperature
            references.append(record)
        return self._sample(
            reference_structures=references,
            num_samples=num_samples,
            temperature=temperature,
            random_seed=random_seed,
        )
