"""Test the api for the design domain."""

from unittest.mock import MagicMock


import pytest

from openprotein.design import api
from openprotein.design.schemas import (
    Criteria,
    Criterion,
    DesignConstraint,
    ModelCriterion,
    ScorerCriterion,
)
from openprotein.jobs import JobType


@pytest.fixture
def criteria() -> Criteria:
    mc = ModelCriterion(model_id="m1", measurement_name="p1") > 1
    return Criteria([Criterion([mc])])


@pytest.fixture
def job_response() -> dict:
    return {
        "job_id": "job-123",
        "status": "SUCCESS",
        "created_date": "2023-01-01T00:00:00",
        "job_type": JobType.designer.value,
    }


def test_designs_list(mock_session: MagicMock):
    mock_session.get.return_value.json.return_value = []
    api.designs_list(mock_session)
    mock_session.get.assert_called_once_with("v1/designer/design")


def test_designer_create_genetic_algorithm(mock_session: MagicMock):
    mock_session.post.return_value.json.return_value = {
        "job_id": "job-123",
        "status": "SUCCESS",
        "created_date": "2023-01-01T00:00:00",
        "job_type": JobType.designer.value,
    }
    mc = ModelCriterion(model_id="m1", measurement_name="p1") > 1
    criteria = Criteria([Criterion([mc])])

    api.designer_create_genetic_algorithm(
        mock_session, assay_id="a1", criteria=criteria
    )
    mock_session.post.assert_called_once()
    call_args, call_kwargs = mock_session.post.call_args
    assert call_kwargs["json"]["assay_id"] == "a1"
    assert "criteria" in call_kwargs["json"]


def test_designer_create_genetic_algorithm_with_initial_sequences(
    mock_session: MagicMock, criteria: Criteria, job_response: dict
):
    mock_session.post.return_value.json.return_value = job_response

    api.designer_create_genetic_algorithm(
        mock_session, criteria=criteria, initial_sequences=["AAAA", "AACA"]
    )
    body = mock_session.post.call_args.kwargs["json"]
    assert "assay_id" not in body
    assert body["initial_sequences"] == ["AAAA", "AACA"]


def test_designer_create_genetic_algorithm_requires_a_starting_point(
    mock_session: MagicMock, criteria: Criteria
):
    with pytest.raises(ValueError, match="assay_id or initial_sequences"):
        api.designer_create_genetic_algorithm(mock_session, criteria=criteria)


def test_designer_create_mcmc(
    mock_session: MagicMock, criteria: Criteria, job_response: dict
):
    mock_session.post.return_value.json.return_value = job_response

    job = api.designer_create_mcmc(
        mock_session,
        criteria=criteria,
        assay_id="a1",
        num_steps=5,
        pop_size=8,
        max_mutations=2,
        temperature=0.5,
        final_temperature=0.1,
        proposals_per_step=4,
        seed=7,
    )
    assert job.job_id == "job-123"
    endpoint = mock_session.post.call_args.args[0]
    assert endpoint.endswith("/mcmc")
    body = mock_session.post.call_args.kwargs["json"]
    assert body == {
        "assay_id": "a1",
        "criteria": criteria.model_dump(),
        "num_steps": 5,
        "pop_size": 8,
        "max_mutations": 2,
        "temperature": 0.5,
        "final_temperature": 0.1,
        "proposals_per_step": 4,
        "seed": 7,
        "allowed_tokens": {},
    }


def test_designer_create_mcmc_with_initial_sequences_and_scorer(
    mock_session: MagicMock, job_response: dict
):
    mock_session.post.return_value.json.return_value = job_response
    sc = (
        ScorerCriterion(
            model_id="poet-2",
            method_path="batch/loglikelihood",
            output_name="loglikelihood",
        )
        > 0.0
    )

    api.designer_create_mcmc(mock_session, criteria=sc, initial_sequences=["AAAA"])
    body = mock_session.post.call_args.kwargs["json"]
    assert "assay_id" not in body
    assert body["initial_sequences"] == ["AAAA"]
    assert body["criteria"] == Criteria([Criterion([sc])]).model_dump()


def test_designer_create_mcmc_normalizes_allowed_tokens(
    mock_session: MagicMock, criteria: Criteria, job_response: dict
):
    mock_session.post.return_value.json.return_value = job_response
    constraint = DesignConstraint("AC")

    api.designer_create_mcmc(
        mock_session, criteria=criteria, assay_id="a1", allowed_tokens=constraint
    )
    body = mock_session.post.call_args.kwargs["json"]
    assert body["allowed_tokens"] == {1: ["A"], 2: ["C"]}


def test_designer_create_mcmc_requires_a_starting_point(
    mock_session: MagicMock, criteria: Criteria
):
    with pytest.raises(ValueError, match="assay_id or initial_sequences"):
        api.designer_create_mcmc(mock_session, criteria=criteria)


def test_decode_design_results_stream_with_scorer_columns():
    """A scorer subcriterion contributes a subscore column but no predictions."""
    header = [
        "step",
        "sample_index",
        "sequence",
        "score1",
        "score2",
        "score1:subscore1:score",
        "score2:subscore1:score",
        "score2:subscore1:y_mu",
        "score2:subscore1:y_var",
    ]
    rows = [header, ["0", "0", "AAAA", "1.5", "2.5", "1.5", "2.5", "0.5", "0.25"]]

    (result,) = list(api.decode_design_results_stream(iter(rows)))
    assert result.step == 1
    assert result.sample_index == 1
    assert result.sequence == "AAAA"
    assert result.scores.tolist() == [1.5, 2.5]
    assert result.subscores.tolist() == [1.5, 2.5]
    assert result.means.tolist() == [0.5]
    assert result.vars.tolist() == [0.25]


def test_decode_design_results_stream_scorer_only_has_no_predictions():
    header = ["step", "sample_index", "sequence", "score1", "score1:subscore1:score"]
    rows = [header, ["0", "0", "AAAA", "1.5", "1.5"]]

    (result,) = list(api.decode_design_results_stream(iter(rows)))
    assert result.scores.tolist() == [1.5]
    assert result.subscores.tolist() == [1.5]
    assert result.means.size == 0
    assert result.vars.size == 0


def test_decode_design_results_stream_scorer_value_column():
    """A scorer subcriterion's ':value' column is metadata, not a subscore."""
    header = [
        "step",
        "sample_index",
        "sequence",
        "score1",
        "score1:subscore1:score",
        "score1:subscore1:value",
    ]
    rows = [header, ["0", "0", "AAAA", "1.5", "1.5", "-3.25"]]

    (result,) = list(api.decode_design_results_stream(iter(rows)))
    assert result.scores.tolist() == [1.5]
    assert result.subscores.tolist() == [1.5]
    assert result.means.size == 0
    assert result.vars.size == 0


def test_decode_design_results_stream_mixed_scorer_model_and_n_mutations():
    """Scorer ':value' columns stay out of subscores, means and vars."""
    header = [
        "step",
        "sample_index",
        "sequence",
        "score1",
        "score2",
        "score1:subscore1:score",
        "score1:subscore2:score",
        "score2:subscore1:score",
        "score1:subscore1:value",
        "score1:subscore2:y_mu",
        "score1:subscore2:y_var",
    ]
    rows = [
        header,
        ["0", "0", "AAAA", "1.5", "2.5", "0.25", "0.75", "2.0", "-3.25", "0.5", "0.1"],
    ]

    (result,) = list(api.decode_design_results_stream(iter(rows)))
    assert result.scores.tolist() == [1.5, 2.5]
    assert result.subscores.tolist() == [0.25, 0.75, 2.0]
    assert result.means.tolist() == [0.5]
    assert result.vars.tolist() == [0.1]


def test_decode_design_results_stream_ignores_unknown_metadata_columns():
    header = [
        "step",
        "sample_index",
        "sequence",
        "score1",
        "score1:subscore1:score",
        "score1:subscore1:value",
        "score1:subscore1:value_std",
    ]
    rows = [header, ["0", "0", "AAAA", "1.5", "1.5", "-3.25", "0.4"]]

    (result,) = list(api.decode_design_results_stream(iter(rows)))
    assert result.subscores.tolist() == [1.5]
    assert result.means.size == 0
    assert result.vars.size == 0


def test_decode_design_result_accepts_block_start_indices():
    row = ["0", "0", "AAAA", "1.5", "1.5", "0.5", "0.25"]

    result = api.decode_design_result(row, 3, 4, 5)
    assert result.scores.tolist() == [1.5]
    assert result.subscores.tolist() == [1.5]
    assert result.means.tolist() == [0.5]
    assert result.vars.tolist() == [0.25]


def test_decode_design_result_requires_indices():
    with pytest.raises(ValueError, match="column indices"):
        api.decode_design_result(["0", "0", "AAAA"])
