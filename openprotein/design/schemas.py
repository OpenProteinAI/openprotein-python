"""Schemas for the OpenProtein design system."""

from datetime import datetime
from enum import Enum
from typing import Any, Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, RootModel, model_serializer

from openprotein.jobs import Job, JobStatus, JobType
from openprotein.utils.sequence import CHAIN_BREAK

__all__ = [
    "Criteria",
    "Criterion",
    "CriterionType",
    "Design",
    "DesignAlgorithm",
    "DesignConstraint",
    "DesignJob",
    "DesignResult",
    "ModelCriterion",
    "NMutationCriterion",
    "ScorerCriterion",
    "Subcriterion",
    "n_mutations",
]


class CriterionType(str, Enum):
    """
    Enum representing the types of criteria.

    Attributes
    ----------
    model : str
        Criterion type for model-based criteria.
    scorer : str
        Criterion type for scorer-based criteria.
    n_mutations : str
        Criterion type for mutation count-based criteria.
    """

    model = "model"
    scorer = "scorer"
    n_mutations = "n_mutations"


class Subcriterion(BaseModel):
    """
    Base class for subcriteria.

    Attributes
    ----------
    criterion_type : CriterionType
        The type of the criterion.
    """

    criterion_type: CriterionType

    def __and__(self, other: "Subcriterion | Criterion | Any") -> "Criterion":
        """
        Combine this subcriterion with another using logical AND.

        Parameters
        ----------
        other : Subcriterion or Criterion or Any
            The other subcriterion or criterion to combine.

        Returns
        -------
        Criterion
            A new Criterion with the two subcriteria AND-ed.

        Raises
        ------
        ValueError
            If `other` is not a Subcriterion or Criterion.
        """
        others = []
        if isinstance(other, Subcriterion):
            others = [other]
        elif isinstance(other, Criterion):
            others = other.root
        else:
            raise ValueError(
                f"Expected to chain only with criterion or subcriterion, got {type(other)}"
            )
        return Criterion([self] + others)  # type: ignore - doesnt like Self

    def __or__(self, other: "Subcriterion | Criterion | Any") -> "Criteria":
        """
        Combine this subcriterion with another using logical OR.

        Parameters
        ----------
        other : Subcriterion or Criterion or Any
            The other subcriterion or criterion to combine.

        Returns
        -------
        Criteria
            A new Criteria with the two subcriteria OR-ed.

        Raises
        ------
        ValueError
            If `other` is not a Subcriterion or Criterion.
        """
        if isinstance(other, Criterion):
            pass
        elif isinstance(other, Subcriterion):
            other = Criterion([other])
        else:
            raise ValueError(
                f"Expected to chain only with criterion or subcriterion, got {type(other)}"
            )
        return Criteria([Criterion([self]), other])


class ModelCriterion(Subcriterion):
    """
    Subcriterion for model-based criteria.

    Attributes
    ----------
    criterion_type : CriterionType
        The type of the criterion (always 'model').
    model_id : str
        The identifier of the model.
    measurement_name : str
        The name of the measurement.
    criterion : ModelCriterion.Criterion
        The criterion details.
    """

    class Criterion(BaseModel):
        """
        Inner class representing the details of a model criterion.

        Attributes
        ----------
        weight : float
            The weight of the criterion.
        direction : DirectionEnum or None
            The direction of the comparison.
        target : float or None
            The target value for the criterion.
        """

        class DirectionEnum(str, Enum):
            """
            Enum for direction of comparison.

            Attributes
            ----------
            gt : str
                Greater than.
            lt : str
                Less than.
            eq : str
                Equal to.
            """

            gt = ">"
            lt = "<"
            eq = "="

        weight: float = 1.0
        direction: DirectionEnum | None = None
        target: float | None = None

    criterion_type: CriterionType = CriterionType.model
    model_id: str
    measurement_name: str
    criterion: Criterion = Criterion()

    model_config = ConfigDict(protected_namespaces=())

    def __mul__(self, weight: float) -> "ModelCriterion":
        """
        Set the weight of the criterion.

        Parameters
        ----------
        weight : float
            The weight to set.

        Returns
        -------
        ModelCriterion
            The updated ModelCriterion.
        """
        self.criterion.weight = weight
        return self

    def __lt__(self, other: float) -> "ModelCriterion":
        """
        Set the criterion to less than a target value.

        Parameters
        ----------
        other : float
            The target value.

        Returns
        -------
        ModelCriterion
            The updated ModelCriterion.
        """
        self.criterion.target = other
        self.criterion.direction = ModelCriterion.Criterion.DirectionEnum.lt
        return self

    def __gt__(self, other: float) -> "ModelCriterion":
        """
        Set the criterion to greater than a target value.

        Parameters
        ----------
        other : float
            The target value.

        Returns
        -------
        ModelCriterion
            The updated ModelCriterion.
        """
        self.criterion.target = other
        self.criterion.direction = ModelCriterion.Criterion.DirectionEnum.gt
        return self

    def __eq__(self, other: float) -> "ModelCriterion":
        """
        Set the criterion to equal a target value.

        Parameters
        ----------
        other : float
            The target value.

        Returns
        -------
        ModelCriterion
            The updated ModelCriterion.
        """
        self.criterion.target = other
        self.criterion.direction = ModelCriterion.Criterion.DirectionEnum.eq
        return self

    __rmul__ = __mul__

    @model_serializer(mode="wrap")
    def validate_criterion_before_serialize(self, handler):
        """
        Validate the criterion before serialization.

        Parameters
        ----------
        handler : callable
            The serialization handler.

        Returns
        -------
        Any
            The serialized object.

        Raises
        ------
        ValueError
            If direction or target is not set.
        """
        if (
            self.criterion is None
            or self.criterion.direction is None
            or self.criterion.target is None
        ):
            raise ValueError("Expected direction and target to be set")
        return handler(self)


class ScorerCriterion(Subcriterion):
    """
    Subcriterion for scorer-based criteria.

    Attributes
    ----------
    criterion_type : CriterionType
        The type of the criterion (always 'scorer').
    model_id : str
        The identifier of the model providing the scorer, e.g. 'poet-2'.
    method_path : str
        The scoring method path, e.g. 'batch/loglikelihood'.
    output_name : str
        The name of the scorer output to use, e.g. 'loglikelihood'.
    criterion : ModelCriterion.Criterion or None
        The criterion details.
    method_args : dict
        Extra arguments passed to the scoring method.
    """

    criterion_type: CriterionType = CriterionType.scorer
    model_id: str
    method_path: str
    output_name: str
    criterion: ModelCriterion.Criterion | None = None
    method_args: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(protected_namespaces=())

    def _ensure_criterion(self) -> ModelCriterion.Criterion:
        if self.criterion is None:
            self.criterion = ModelCriterion.Criterion()
        return self.criterion

    def __mul__(self, weight: float) -> "ScorerCriterion":
        """
        Set the weight of the criterion.

        Parameters
        ----------
        weight : float
            The weight to set.

        Returns
        -------
        ScorerCriterion
            The updated ScorerCriterion.
        """
        self._ensure_criterion().weight = weight
        return self

    def _set_target(
        self, target: float, direction: "ModelCriterion.Criterion.DirectionEnum"
    ) -> "ScorerCriterion":
        criterion = self._ensure_criterion()
        criterion.target = target
        criterion.direction = direction
        return self

    def __lt__(self, other: float) -> "ScorerCriterion":
        """
        Set the criterion to less than a target value.

        Parameters
        ----------
        other : float
            The target value.

        Returns
        -------
        ScorerCriterion
            The updated ScorerCriterion.
        """
        return self._set_target(other, ModelCriterion.Criterion.DirectionEnum.lt)

    def __gt__(self, other: float) -> "ScorerCriterion":
        """
        Set the criterion to greater than a target value.

        Parameters
        ----------
        other : float
            The target value.

        Returns
        -------
        ScorerCriterion
            The updated ScorerCriterion.
        """
        return self._set_target(other, ModelCriterion.Criterion.DirectionEnum.gt)

    def __eq__(self, other: float) -> "ScorerCriterion":
        """
        Set the criterion to equal a target value.

        Parameters
        ----------
        other : float
            The target value.

        Returns
        -------
        ScorerCriterion
            The updated ScorerCriterion.
        """
        return self._set_target(other, ModelCriterion.Criterion.DirectionEnum.eq)

    __rmul__ = __mul__

    @model_serializer(mode="wrap")
    def validate_criterion_before_serialize(self, handler):
        """
        Validate the criterion before serialization.

        Parameters
        ----------
        handler : callable
            The serialization handler.

        Returns
        -------
        Any
            The serialized object.

        Raises
        ------
        ValueError
            If direction or target is not set.
        """
        if (
            self.criterion is None
            or self.criterion.direction is None
            or self.criterion.target is None
        ):
            raise ValueError("Expected direction and target to be set")
        return handler(self)


class NMutationCriterion(Subcriterion):
    """
    Subcriterion for mutation count-based criteria.

    Attributes
    ----------
    criterion_type : CriterionType
        The type of the criterion (always 'n_mutations').
    sequences : list of str
        List of sequences.
    """

    criterion_type: CriterionType = CriterionType.n_mutations
    sequences: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def remove_empty_sequences(self, handler):
        """
        Remove empty sequences before serialization.

        Parameters
        ----------
        handler : callable
            The serialization handler.

        Returns
        -------
        dict
            The serialized object with empty sequences removed.
        """
        d = handler(self)
        if not d["sequences"]:
            del d["sequences"]
        return d


n_mutations = NMutationCriterion


class Criterion(RootModel):
    """
    Class representing a logical AND of subcriteria.

    Use ``&`` to combine subcriteria. Subcriteria of different types may be
    combined in one group; use ``|`` for separate groups.

    Attributes
    ----------
    root : list of Subcriterion
        The list of subcriteria.
    """

    root: list[ModelCriterion | ScorerCriterion | NMutationCriterion | Subcriterion]

    def __and__(self, other: "Criterion | Subcriterion") -> "Criterion":
        """
        Combine this criterion with another using logical AND.

        Parameters
        ----------
        other : Criterion or Subcriterion
            The other criterion or subcriterion to combine.

        Returns
        -------
        Criterion
            A new Criterion with the two criteria AND-ed.
        """
        others = []

        if isinstance(other, Subcriterion):
            others = [other]
        elif isinstance(other, Criterion):
            others = other.root

        return Criterion(self.root + others)

    def __or__(self, other: "Criterion | Subcriterion") -> "Criteria":
        """
        Combine this criterion with another using logical OR.

        Parameters
        ----------
        other : Criterion or Subcriterion
            The other criterion or subcriterion to combine.

        Returns
        -------
        Criteria
            A new Criteria with the two criteria OR-ed.
        """
        if isinstance(other, Criterion):
            pass
        elif isinstance(other, Subcriterion):
            other = Criterion([other])

        return Criteria([self, other])


class Criteria(RootModel):
    """
    Class representing a logical OR of criteria.

    Use ``|`` to combine criterion groups. Multiplying a ``ModelCriterion``
    by a weight updates that criterion in place.

    Attributes
    ----------
    root : list of Criterion
        The list of criteria.
    """

    root: list[Criterion]

    def __or__(self, other: "Criterion | Subcriterion | Criteria") -> "Criteria":
        """
        Combine this criteria with another using logical OR.

        Parameters
        ----------
        other : Criterion or Subcriterion or Criteria
            The other criterion, subcriterion, or criteria to combine.

        Returns
        -------
        Criteria
            A new Criteria with the two criteria OR-ed.
        """
        if isinstance(other, Criteria):
            pass
        if isinstance(other, Criterion):
            other = Criteria([other])
        elif isinstance(other, Subcriterion):
            other = Criteria([Criterion([other])])

        return Criteria(self.root + other.root)


class DesignConstraint:
    """
    Class for managing design constraints on a sequence.

    Positions are 1-indexed over the full sequence, including any ``:`` chain
    breaks. Chain-break positions are fixed and cannot be constrained.

    Attributes
    ----------
    sequence : str
        The sequence to constrain.
    mutations : dict of int to set of str
        Allowed amino acids at each position.
    """

    def __init__(self, sequence: str):
        """
        Initialize the design constraint.

        Parameters
        ----------
        sequence : str
            The sequence to constrain.
        """
        self.sequence = sequence
        self.mutations = self.initialize(sequence)

    def initialize(self, sequence: str) -> dict[int, set[str]]:
        """
        Initialize with no changes allowed to the sequence.

        Parameters
        ----------
        sequence : str
            The sequence to constrain.

        Returns
        -------
        dict of int to set of str
            Allowed amino acids at each position.
        """
        return {i: {aa} for i, aa in enumerate(sequence, start=1) if aa != CHAIN_BREAK}

    def _resolve(
        self,
        amino_acids: list[str] | str | None,
        positions: int | list[int] | None,
    ) -> tuple[list[str], list[int]]:
        if isinstance(positions, int):
            positions = [positions]
        elif positions is None:
            positions = [
                i for i, aa in enumerate(self.sequence, start=1) if aa != CHAIN_BREAK
            ]
        if isinstance(amino_acids, str):
            amino_acids = list(amino_acids)
        elif amino_acids is None:
            amino_acids = sorted(set(self.sequence) - {CHAIN_BREAK})

        if CHAIN_BREAK in amino_acids:
            raise ValueError(f"'{CHAIN_BREAK}' cannot be an allowed token")
        for position in positions:
            if (
                1 <= position <= len(self.sequence)
                and self.sequence[position - 1] == CHAIN_BREAK
            ):
                raise ValueError(f"position {position} is a chain break")
        return amino_acids, positions

    def allow(
        self,
        amino_acids: list[str] | str | None = None,
        positions: int | list[int] | None = None,
    ) -> None:
        """
        Allow specific amino acids at given positions.

        Parameters
        ----------
        amino_acids : list of str or str or None, optional
            Amino acids to allow. If None, allows all amino acids in the sequence.
        positions : int or list of int or None, optional
            Positions to allow amino acids at. If None, allows at all positions.
        """
        amino_acids, positions = self._resolve(amino_acids, positions)

        for position in positions:
            if position in self.mutations:
                for aa in amino_acids:
                    self.mutations[position].add(aa)
            else:
                self.mutations[position] = set(amino_acids)

    def remove(
        self,
        amino_acids: list[str] | str | None = None,
        positions: int | list[int] | None = None,
    ) -> None:
        """
        Remove specific amino acids from being allowed at given positions.

        Parameters
        ----------
        amino_acids : list of str or str or None, optional
            Amino acids to remove. If None, removes all amino acids in the sequence.
        positions : int or list of int or None, optional
            Positions to remove amino acids from. If None, removes from all positions.
        """
        amino_acids, positions = self._resolve(amino_acids, positions)

        for position in positions:
            if position in self.mutations:
                for aa in amino_acids:
                    if aa in self.mutations[position]:
                        self.mutations[position].remove(aa)

    def as_dict(self) -> dict[int, list[str]]:
        """
        Convert the internal mutations representation into a dictionary.

        Returns
        -------
        dict of int to list of str
            Allowed amino acids at each position.
        """
        return {i: list(aa) for i, aa in self.mutations.items()}


class DesignAlgorithm(str, Enum):
    """
    Enum representing design algorithms.

    Attributes
    ----------
    genetic_algorithm : str
        Genetic algorithm.
    mcmc : str
        Markov chain Monte Carlo.
    """

    genetic_algorithm = "genetic-algorithm"
    mcmc = "mcmc"


class Design(BaseModel):
    """
    Class representing a design.

    Attributes
    ----------
    id : str
        The design identifier.
    status : JobStatus
        The status of the design job.
    progress_counter : int
        The progress counter.
    created_date : datetime
        The creation date.
    algorithm : DesignAlgorithm
        The design algorithm used.
    num_rows : int
        The number of rows.
    num_steps : int
        The number of steps.
    assay_id : str or None
        The assay identifier, or None for assay-free designs.
    initial_sequences : list of str or None
        Sequences the design was seeded with.
    criteria : Criteria
        The design criteria.
    allowed_tokens : dict of str to list of str or None
        Allowed tokens for the design.
    pop_size : int
        Population size.
    n_offsprings : int or None
        Number of offsprings (GA parameter).
    crossover_prob : float or None
        Crossover probability (GA parameter).
    crossover_prob_pointwise : float or None
        Pointwise crossover probability (GA parameter).
    mutation_average_mutations_per_seq : int or None
        Average number of mutations per sequence (GA parameter).
    max_mutations : int or None
        Maximum number of mutations from the starting sequence (MCMC parameter).
    temperature : float or None
        Sampling temperature (MCMC parameter).
    final_temperature : float or None
        Temperature at the final step, for annealing (MCMC parameter).
    proposals_per_step : int or None
        Number of proposals per step (MCMC parameter).
    seed : int or None
        Random seed (MCMC parameter).
    """

    id: str
    status: JobStatus
    progress_counter: int
    created_date: datetime
    algorithm: DesignAlgorithm
    num_rows: int
    num_steps: int
    assay_id: str | None = None
    initial_sequences: list[str] | None = None
    criteria: Criteria
    allowed_tokens: dict[str, list[str]] | None
    pop_size: int
    n_offsprings: int | None = None
    crossover_prob: float | None = None
    crossover_prob_pointwise: float | None = None
    mutation_average_mutations_per_seq: int | None = None
    max_mutations: int | None = None
    temperature: float | None = None
    final_temperature: float | None = None
    proposals_per_step: int | None = None
    seed: int | None = None

    def is_done(self):
        """
        Check if the design job is done.

        Returns
        -------
        bool
            True if the job is done, False otherwise.
        """
        return self.status.done()


class DesignJob(Job):
    """
    Class representing a design job.

    Attributes
    ----------
    job_type : Literal[JobType.designer]
        Discriminator identifying a design job.
    """

    job_type: Literal[JobType.designer]


class DesignResult(NamedTuple):
    """One row of design output.

    Attributes
    ----------
    step : int
        One-based design step associated with the row.
    sample_index : int
        One-based sample index in the design.
    sequence : str
        Designed sequence.
    scores : numpy.ndarray
        Scores for the criterion groups.
    subscores : numpy.ndarray
        Subscores for the flattened subcriteria.
    means : numpy.ndarray
        Means for model subcriteria.
    vars : numpy.ndarray
        Variances for model subcriteria.

    Notes
    -----
    The meanings and axes of the score arrays depend on the design output and
    are not specified by this type.
    """

    step: int
    sample_index: int
    sequence: str
    scores: np.ndarray
    subscores: np.ndarray
    means: np.ndarray
    vars: np.ndarray
