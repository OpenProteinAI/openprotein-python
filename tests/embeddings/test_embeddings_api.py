"""Test the api for the embeddings domain."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from openprotein.embeddings import api
from openprotein.jobs import JobStatus, JobType


def test_list_models(mock_session: MagicMock):
    mock_session.get.return_value.json.return_value = ["model1", "model2"]
    result = api.list_models(mock_session)
    mock_session.get.assert_called_once_with("v1/embeddings/models", params={})
    assert result == ["model1", "model2"]


def test_list_models_verbose(mock_session: MagicMock):
    mock_session.get.return_value.json.return_value = [
        {
            "model_id": "model1",
            "description": {"summary": "Model 1"},
            "dimension": 128,
            "output_types": ["embedding"],
            "input_tokens": ["protein"],
            "token_descriptions": [],
        },
        {
            "model_id": "model2",
            "description": {"summary": "Model 2"},
            "dimension": 256,
            "output_types": ["embedding"],
            "input_tokens": ["protein"],
            "token_descriptions": [],
        },
    ]
    result = api.list_models(mock_session, verbose=True)
    mock_session.get.assert_called_once_with(
        "v1/embeddings/models", params={"verbose": "true"}
    )
    assert len(result) == 2
    assert all(isinstance(m, api.ModelMetadata) for m in result)
    assert result[0].id == "model1"
    assert result[1].id == "model2"


def test_get_model(mock_session: MagicMock):
    mock_session.get.return_value.json.return_value = {
        "model_id": "model1",
        "description": {"summary": "A test model"},
        "dimension": 128,
        "output_types": ["embedding"],
        "input_tokens": ["protein"],
        "token_descriptions": [],
    }
    api.get_model(mock_session, "model1")
    mock_session.get.assert_called_once_with("v1/embeddings/models/model1")


def test_get_request_sequences(mock_session: MagicMock):
    job_id = "job_123"
    job_type = JobType.embeddings_embed
    expected_sequences = [b"seq1", b"seq2"]
    mock_session.get.return_value.json.return_value = expected_sequences

    sequences = api.get_request_sequences(mock_session, job_id, job_type)

    path = "v1" + job_type.value
    endpoint = path + f"/{job_id}/sequences"
    mock_session.get.assert_called_once_with(endpoint)
    assert sequences == expected_sequences


def test_request_get_sequence_result(mock_session: MagicMock):
    job_id = "job_123"
    sequence = b"seq1"
    job_type = JobType.embeddings_embed
    expected_content = b"result_content"
    mock_session.get.return_value.content = expected_content

    content = api.request_get_sequence_result(mock_session, job_id, sequence, job_type)

    path = "v1" + job_type.value
    endpoint = path + f"/{job_id}/{sequence.decode()}"
    mock_session.get.assert_called_once_with(endpoint)
    assert content == expected_content


def test_result_decode():
    arr = np.array([1.0, 2.0, 3.0])
    encoded = arr.tobytes()
    with pytest.raises(ValueError):
        api.result_decode(encoded)


@pytest.mark.parametrize(
    "api_func, schema_class, job_type",
    [
        (api.request_post, api.EmbeddingsJob, JobType.embeddings_embed),
        (api.request_logits_post, api.LogitsJob, JobType.embeddings_logits),
        (api.request_attn_post, api.AttnJob, JobType.embeddings_attn),
        (api.request_score_post, api.ScoreJob, JobType.poet_score),
    ],
)
def test_embedding_request_posts(
    mock_session: MagicMock, api_func, schema_class, job_type
):
    model_id = "test_model"
    sequences = ["ACGT"]
    job_id = "job-123"

    mock_response_json = {
        "job_id": job_id,
        "status": JobStatus.SUCCESS,
        "job_type": job_type,
        "created_date": "2023-01-01T00:00:00",
    }
    mock_session.post.return_value.json.return_value = mock_response_json

    kwargs = {"prompt_id": "prompt1"} if "score" in api_func.__name__ else {}
    job = api_func(mock_session, model_id, sequences, **kwargs)

    assert isinstance(job, schema_class)
    assert job.job_id == job_id
    mock_session.post.assert_called_once()
    # Further checks on the endpoint and body could be added here


def test_request_generate_post_with_query_id_list(mock_session: MagicMock):
    mock_session.post.return_value.json.return_value = {
        "job_id": "job-123",
        "status": JobStatus.SUCCESS,
        "job_type": JobType.embeddings_generate,
        "created_date": "2023-01-01T00:00:00",
    }

    api.request_generate_post(
        session=mock_session,
        model_id="proteinmpnn",
        num_samples=4,
        query_id=["q-1", "q-2"],
        use_query_structure_in_decoder=False,
        random_seed=123,
    )

    mock_session.post.assert_called_once()
    _, kwargs = mock_session.post.call_args
    assert kwargs["json"]["query_id"] == ["q-1", "q-2"]
    assert kwargs["json"]["use_query_structure_in_decoder"] is False


@pytest.mark.parametrize("model_id", ["poet", "poet-2"])
def test_request_generate_post_sends_top_k_and_top_p(
    mock_session: MagicMock, model_id: str
):
    mock_session.post.return_value.json.return_value = {
        "job_id": "job-123",
        "status": JobStatus.PENDING,
        "job_type": JobType.poet_generate,
        "created_date": "2023-01-01T00:00:00",
    }

    api.request_generate_post(
        session=mock_session,
        model_id=model_id,
        num_samples=4,
        top_k=5,
        top_p=0.9,
        random_seed=7,
        prompt_id="prompt-1",
    )

    _, kwargs = mock_session.post.call_args
    assert kwargs["json"] == {
        "n_sequences": 4,
        "temperature": 1.0,
        "maxlen": 1000,
        "top_k": 5,
        "top_p": 0.9,
        "seed": 7,
        "prompt_id": "prompt-1",
    }


def test_request_generate_post_rejects_query_id_list_for_poet(mock_session: MagicMock):
    """poet v1 does not support query_id in generation (including list form)."""
    with pytest.raises(
        AssertionError, match="Model with id poet does not support query"
    ):
        api.request_generate_post(
            session=mock_session,
            model_id="poet",
            query_id=["q-1"],
        )


def test_request_generate_post_takes_topk_and_topp_as_top_k_and_top_p(
    mock_session: MagicMock,
):
    mock_session.post.return_value.json.return_value = {
        "job_id": "job-123",
        "status": JobStatus.PENDING,
        "job_type": JobType.poet_generate,
        "created_date": "2023-01-01T00:00:00",
    }
    with pytest.warns(FutureWarning, match=r"topk=.*0\.19\.0.*0\.20\.0") as record:
        api.request_generate_post(
            session=mock_session, model_id="poet", topk=5, topp=0.9
        )
    assert {w.filename for w in record} == {__file__}
    _, kwargs = mock_session.post.call_args
    assert (kwargs["json"]["top_k"], kwargs["json"]["top_p"]) == (5, 0.9)
    assert not {"topk", "topp"} & set(kwargs["json"])


def test_request_generate_post_rejects_both_top_p_and_topp(mock_session: MagicMock):
    with pytest.warns(FutureWarning), pytest.raises(TypeError, match="not both"):
        api.request_generate_post(
            session=mock_session, model_id="poet", top_p=0.9, topp=0.8
        )
