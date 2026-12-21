"""L2 integration tests for the design domain."""

from unittest.mock import MagicMock

import pytest

from openprotein.design.design import DesignAPI
from openprotein.design.future import DesignFuture
from openprotein.design.schemas import (
    Criteria,
    Criterion,
    ModelCriterion,
    ScorerCriterion,
)
from openprotein.jobs import JobType


@pytest.fixture
def design_api(mock_session: MagicMock) -> DesignAPI:
    return DesignAPI(mock_session)


def test_create_design(design_api: DesignAPI, mock_session: MagicMock):
    # Mock for the POST call that creates the design
    mock_session.post.return_value.status_code = 200
    mock_session.post.return_value.json.return_value = {
        "job_id": "job-123",
        "status": "SUCCESS",
        "job_type": JobType.designer.value,
        "created_date": "2023-01-01T00:00:00",
    }
    # Mock for the GET call that happens inside the DesignFuture constructor
    mock_session.get.return_value.status_code = 200
    mock_session.get.return_value.json.return_value = {
        "id": "design-123",
        "status": "SUCCESS",
        "progress_counter": 100,
        "created_date": "2023-01-01T00:00:00",
        "algorithm": "genetic-algorithm",
        "num_rows": 10,
        "num_steps": 10,
        "assay_id": "a1",
        "criteria": Criteria(root=[]).model_dump(),
        "allowed_tokens": {},
        "pop_size": 128,
        "n_offsprings": 256,
        "crossover_prob": 0.8,
        "crossover_prob_pointwise": 0.1,
        "mutation_average_mutations_per_seq": 2,
    }

    mock_assay = MagicMock()
    mock_assay.id = "a1"
    mc = ModelCriterion(model_id="m1", measurement_name="p1") > 1
    criteria = Criteria([Criterion([mc])])

    future = design_api.create_genetic_algorithm_design(mock_assay, criteria)
    mock_session.post.assert_called_once()
    assert isinstance(future, DesignFuture)


@pytest.fixture
def design_metadata() -> dict:
    return {
        "id": "design-123",
        "status": "SUCCESS",
        "progress_counter": 100,
        "created_date": "2023-01-01T00:00:00",
        "algorithm": "mcmc",
        "num_rows": 10,
        "num_steps": 10,
        "criteria": Criteria(root=[]).model_dump(),
        "allowed_tokens": {},
        "pop_size": 64,
        "initial_sequences": ["AAAA"],
    }


def _mock_responses(mock_session: MagicMock, metadata: dict):
    mock_session.post.return_value.status_code = 200
    mock_session.post.return_value.json.return_value = {
        "job_id": "job-123",
        "status": "SUCCESS",
        "job_type": JobType.designer.value,
        "created_date": "2023-01-01T00:00:00",
    }
    mock_session.get.return_value.status_code = 200
    mock_session.get.return_value.json.return_value = metadata


def test_create_genetic_algorithm_design_from_initial_sequences(
    design_api: DesignAPI, mock_session: MagicMock, design_metadata: dict
):
    design_metadata["algorithm"] = "genetic-algorithm"
    _mock_responses(mock_session, design_metadata)
    mc = ModelCriterion(model_id="m1", measurement_name="p1") > 1

    future = design_api.create_genetic_algorithm_design(
        criteria=Criteria([Criterion([mc])]), initial_sequences=["AAAA"]
    )
    assert isinstance(future, DesignFuture)
    body = mock_session.post.call_args.kwargs["json"]
    assert "assay_id" not in body
    assert body["initial_sequences"] == ["AAAA"]


def test_create_mcmc_design_with_assay(
    design_api: DesignAPI, mock_session: MagicMock, design_metadata: dict
):
    _mock_responses(mock_session, design_metadata)
    mock_assay = MagicMock()
    mock_assay.id = "a1"
    sc = (
        ScorerCriterion(
            model_id="poet-2",
            method_path="batch/loglikelihood",
            output_name="loglikelihood",
        )
        > 0.0
    )

    future = design_api.create_mcmc_design(criteria=sc, assay=mock_assay, seed=7)
    assert isinstance(future, DesignFuture)
    assert mock_session.post.call_args.args[0].endswith("/mcmc")
    body = mock_session.post.call_args.kwargs["json"]
    assert body["assay_id"] == "a1"
    assert body["seed"] == 7
    assert body["num_steps"] == 10
    assert body["pop_size"] == 64
    assert body["max_mutations"] == 3
    assert body["temperature"] == 1.0
    assert body["proposals_per_step"] == 16


def test_create_mcmc_design_from_initial_sequences(
    design_api: DesignAPI, mock_session: MagicMock, design_metadata: dict
):
    _mock_responses(mock_session, design_metadata)
    sc = (
        ScorerCriterion(
            model_id="proteinmpnn",
            method_path="batch/loglikelihood",
            output_name="loglikelihood",
        )
        > 0.0
    )

    future = design_api.create_mcmc_design(
        criteria=sc, initial_sequences=["AAAA"], num_steps=3
    )
    assert isinstance(future, DesignFuture)
    body = mock_session.post.call_args.kwargs["json"]
    assert "assay_id" not in body
    assert body["initial_sequences"] == ["AAAA"]
    assert body["num_steps"] == 3


def test_create_mcmc_design_requires_a_starting_point(
    design_api: DesignAPI, mock_session: MagicMock
):
    sc = (
        ScorerCriterion(
            model_id="poet-2",
            method_path="batch/loglikelihood",
            output_name="loglikelihood",
        )
        > 0.0
    )
    with pytest.raises(ValueError, match="assay or initial_sequences"):
        design_api.create_mcmc_design(criteria=sc)
