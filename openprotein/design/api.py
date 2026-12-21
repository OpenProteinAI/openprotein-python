"""Design REST API for making HTTP calls to our design backend."""

from typing import Iterator

import numpy as np
from pydantic import TypeAdapter

from openprotein import csv
from openprotein.base import APISession

from .schemas import (
    Criteria,
    Criterion,
    Design,
    DesignConstraint,
    DesignJob,
    DesignResult,
    Job,
    Subcriterion,
)

__all__ = [
    "decode_design_result",
    "decode_design_results_stream",
    "design_delete",
    "design_get",
    "designer_create_genetic_algorithm",
    "designer_create_mcmc",
    "designer_get_design_results",
    "designs_list",
]


_PATH_PREFIX = "v1/designer/design"


def designs_list(session: APISession) -> list[Design]:
    """
    List designs.

    Parameters
    ----------
    session : APISession
        Session object for API communication.

    Returns
    -------
    list[Design]
        List of designs.
    """
    endpoint = _PATH_PREFIX
    response = session.get(endpoint)
    return TypeAdapter(list[Design]).validate_python(response.json())


def design_get(session: APISession, design_id: str) -> Design:
    """
    Get design.

    Parameters
    ----------
    session : APISession
        Session object for API communication.
    design_id: str
        ID of design to get.

    Returns
    -------
    Design
        Design metadata.
    """
    endpoint = _PATH_PREFIX + f"/{design_id}"
    response = session.get(endpoint)
    return TypeAdapter(Design).validate_python(response.json())


def designer_create_genetic_algorithm(
    session: APISession,
    assay_id: str | None = None,
    criteria: Criteria | Subcriterion | Criterion | None = None,
    num_steps: int = 25,
    pop_size: int = 1024,  # TODO - rename to library_size
    n_offsprings: int = 5120,
    crossover_prob: float = 1.0,
    crossover_prob_pointwise: float = 0.2,
    mutation_average_mutations_per_seq: int = 1,
    allowed_tokens: DesignConstraint | dict[int, list[str]] = {},
    initial_sequences: list[str] | None = None,
) -> Job:
    """
    Create design using genetic algorithm.

    Parameters
    ----------
    session : APISession
        Session object for API communication.
    assay_id : str | None, optional
        Assay ID to fit GP on and to seed the design from.
    criteria: list[list[DesignCriterion]]
        List of list of design criteria, logically grouping by OR then AND.
    num_steps: int, optional
        The number of steps in the genetic algorithm. Default is 25.
    pop_size: int, optional
        The population size for the genetic algorithm. Default is 1024.
    n_offsprings: int, optional
        The number of offspring for the genetic algorithm. Default is 5120.
    crossover_prob: float, optional
        The crossover probability for the genetic algorithm. Default is 1.
    crossover_prob_pointwise: float, optional
        The pointwise crossover probability for the genetic algorithm. Default is 0.2.
    mutation_average_mutations_per_seq: int, optional
        The average number of mutations per sequence. Default is 1.
    allowed_tokens: DesignConstraint | dict[int, list[str]]
        A dict of positions and allows tokens (e.g. *{1:['G','L']})* ) designating how mutations may occur. Defaults to empty dict.
    initial_sequences: list[str] | None, optional
        Sequences to seed the design with, for designs without an assay.

    Returns
    -------
    DesignJob

    Raises
    ------
    ValueError
        If neither `assay_id` nor `initial_sequences` is given.
    """
    if assay_id is None and initial_sequences is None:
        raise ValueError("Expected one of assay_id or initial_sequences")
    if criteria is None:
        raise ValueError("Expected criteria")
    if isinstance(criteria, Subcriterion):
        criteria = Criteria([Criterion([criteria])])
    elif isinstance(criteria, Criterion):
        criteria = Criteria([criteria])

    if isinstance(allowed_tokens, DesignConstraint):
        allowed_tokens = allowed_tokens.as_dict()

    endpoint = _PATH_PREFIX + "/genetic-algorithm"

    body = {
        "criteria": criteria.model_dump(),
        "num_steps": num_steps,
        "pop_size": pop_size,
        "n_offsprings": n_offsprings,
        "crossover_prob": crossover_prob,
        "crossover_prob_pointwise": crossover_prob_pointwise,
        "mutation_average_mutations_per_seq": mutation_average_mutations_per_seq,
        "allowed_tokens": allowed_tokens,
    }
    if assay_id is not None:
        body["assay_id"] = assay_id
    if initial_sequences is not None:
        body["initial_sequences"] = initial_sequences
    response = session.post(endpoint, json=body)
    return DesignJob.model_validate(response.json())


def designer_create_mcmc(
    session: APISession,
    criteria: Criteria | Subcriterion | Criterion,
    assay_id: str | None = None,
    initial_sequences: list[str] | None = None,
    num_steps: int = 10,
    pop_size: int = 64,
    max_mutations: int | None = 3,
    temperature: float = 1.0,
    final_temperature: float | None = None,
    proposals_per_step: int = 16,
    seed: int | None = None,
    allowed_tokens: DesignConstraint | dict[int, list[str]] = {},
) -> Job:
    """
    Create design using MCMC.

    Parameters
    ----------
    session : APISession
        Session object for API communication.
    criteria: Criteria | Subcriterion | Criterion
        Design criteria, logically grouping by OR then AND.
    assay_id : str | None, optional
        Assay ID to fit GP on and to seed the design from.
    initial_sequences: list[str] | None, optional
        Sequences to seed the design with, for designs without an assay.
    num_steps: int, optional
        The number of MCMC steps. Default is 10.
    pop_size: int, optional
        The number of chains sampled in parallel. Default is 64.
    max_mutations: int | None, optional
        The maximum number of mutations from the starting sequence. Default is 3.
    temperature: float, optional
        The sampling temperature. Default is 1.0.
    final_temperature: float | None, optional
        The temperature at the final step, annealed from `temperature`. Defaults to None, which holds the temperature constant.
    proposals_per_step: int, optional
        The number of proposals made at each step. Default is 16.
    seed: int | None, optional
        Seed for the random number generator. Defaults to None.
    allowed_tokens: DesignConstraint | dict[int, list[str]]
        A dict of positions and allows tokens (e.g. *{1:['G','L']})* ) designating how mutations may occur. Defaults to empty dict.

    Returns
    -------
    DesignJob

    Raises
    ------
    ValueError
        If neither `assay_id` nor `initial_sequences` is given.
    """
    if assay_id is None and initial_sequences is None:
        raise ValueError("Expected one of assay_id or initial_sequences")

    if isinstance(criteria, Subcriterion):
        criteria = Criteria([Criterion([criteria])])
    elif isinstance(criteria, Criterion):
        criteria = Criteria([criteria])

    if isinstance(allowed_tokens, DesignConstraint):
        allowed_tokens = allowed_tokens.as_dict()

    endpoint = _PATH_PREFIX + "/mcmc"

    body = {
        "criteria": criteria.model_dump(),
        "num_steps": num_steps,
        "pop_size": pop_size,
        "max_mutations": max_mutations,
        "temperature": temperature,
        "final_temperature": final_temperature,
        "proposals_per_step": proposals_per_step,
        "seed": seed,
        "allowed_tokens": allowed_tokens,
    }
    if assay_id is not None:
        body["assay_id"] = assay_id
    if initial_sequences is not None:
        body["initial_sequences"] = initial_sequences
    response = session.post(endpoint, json=body)
    return DesignJob.model_validate(response.json())


def design_delete(session: APISession, design_id: str):
    raise NotImplementedError()


def designer_get_design_results(
    session: APISession,
    design_id: str,
    step: int | None = None,
) -> Iterator[list[str]]:
    """
    Get the results for a design ID.

    Parameters
    ----------
    session : APISession
        Session object for API communication.
    design_id : str
        Design ID to retrieve results from.
    step: int | None, optional
        Step of the design whose results to fetch. Defaults to -1, which refers to the last step.

    Returns
    -------
    Iterator[list[str]]
        An iterator over the rows of the design results.
    """
    params = {}
    if step is not None:
        if step != -1:
            step -= 1
        params["step"] = step
    endpoint = _PATH_PREFIX + f"/{design_id}/results"
    response = session.get(endpoint, params=params, stream=True)
    return csv.parse_stream(response.iter_lines())


def _column_indices(header: list[str]) -> dict[str, list[int]]:
    """Group result column indices by the kind of value each column holds.

    A subcriterion may contribute metadata columns beyond its score and
    predictions, each named `score{i}:subscore{j}:{name}`, so a column's kind
    is given by its name.
    """
    indices: dict[str, list[int]] = {
        "scores": [],
        "subscores": [],
        "means": [],
        "vars": [],
    }
    for i, col_name in enumerate(header):
        if col_name.startswith("score") and ":" not in col_name:
            indices["scores"].append(i)
        elif col_name.endswith(":score"):
            indices["subscores"].append(i)
        elif col_name.endswith(":y_mu"):
            indices["means"].append(i)
        elif col_name.endswith(":y_var"):
            indices["vars"].append(i)
    return indices


def decode_design_result(
    row: list[str],
    score_start_index: int | None = None,
    subscore_start_index: int | None = None,
    pred_start_index: int | None = None,
    *,
    score_indices: list[int] | None = None,
    subscore_indices: list[int] | None = None,
    mean_indices: list[int] | None = None,
    var_indices: list[int] | None = None,
) -> DesignResult:
    """
    Decode a row of design results into scores, subscores and predictions.

    Pass either the column indices of each kind of value, as
    `decode_design_results_stream` does, or the start indices of the contiguous
    score, subscore and prediction blocks.

    Args:
        row: One row of design results, as yielded by `designer_get_design_results`.
        score_start_index: Index of the first score column.
        subscore_start_index: Index of the first subscore column, which also
            marks the end of the scores.
        pred_start_index: Index of the first prediction column, which also marks
            the end of the subscores. Predictions alternate mean and variance
            from this column onward.
        score_indices: Indices of the score columns.
        subscore_indices: Indices of the subscore columns.
        mean_indices: Indices of the prediction mean columns.
        var_indices: Indices of the prediction variance columns.

    Returns:
        The decoded row. `step` and `sample_index` are returned 1-based.
    """
    if score_indices is not None:
        scores = np.array([float(row[i]) for i in score_indices])
        subscores = np.array([float(row[i]) for i in subscore_indices or []])
        means = np.array([float(row[i]) for i in mean_indices or []])
        vars = np.array([float(row[i]) for i in var_indices or []])
    else:
        if (
            score_start_index is None
            or subscore_start_index is None
            or pred_start_index is None
        ):
            raise ValueError("Expected column indices or block start indices")
        scores = np.array(
            [float(score) for score in row[score_start_index:subscore_start_index]]
        )
        subscores = np.array(
            [float(subscore) for subscore in row[subscore_start_index:pred_start_index]]
        )
        preds = np.array([float(pred) for pred in row[pred_start_index:]])
        means = preds[::2]
        vars = preds[1::2]
    result = DesignResult(
        step=int(row[0]) + 1,
        sample_index=int(row[1]) + 1,
        sequence=row[2],
        scores=scores,
        subscores=subscores,
        means=means,
        vars=vars,
    )
    return result


def decode_design_results_stream(
    data: Iterator[list[str]], header: list[str] | None = None
) -> Iterator[DesignResult]:
    """
    Decode design results.

    Args:
        data: Iterator[list[str]]
            Data in the form of an iterator of list of string-encoded values
        header: list[str] | None, optional
            Headers describing the data. Should be same length as each row returned from the data iterator.
            Defaults to None, which means the first row in the iterator should be header.

    Returns:
        step: int
            Step index of the design.
        sample_index: int
            Index of the sample in the overall design.
        sequence: str
            Output designed sequence.
        scores: np.ndarray[float]
            M array of scores based on provided criteria (M groups of subcriteria).
        subscores: np.ndarray[float]
            N array of subscores based on provided criteria (flattened N subcriteria).
        means: np.ndarray[float]
            K array of means for each model subscriterion.
        vars: np.ndarray[float]
            K array of variances for each model subscriterion.
    """
    if header is None:
        header = next(data)
        if header[0].isnumeric():
            raise ValueError(
                "Expected first row in data to be header of 'step','sample_index',..."
            )
    indices = _column_indices(header)
    for row in data:
        yield decode_design_result(
            row=row,
            score_indices=indices["scores"],
            subscore_indices=indices["subscores"],
            mean_indices=indices["means"],
            var_indices=indices["vars"],
        )
