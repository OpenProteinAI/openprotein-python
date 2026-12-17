"""Local fake-HTTP contract test for the public three-stage v1 chain."""

from typing import Any
from unittest.mock import MagicMock

from openprotein.data import DataAPI
from openprotein.models import ModelsAPI
from openprotein.search import SearchAPI

CREATED = "2026-09-14T12:00:00Z"


def _job(job_id: str, job_type: str):
    return {
        "job_id": job_id,
        "job_type": job_type,
        "status": "PENDING",
        "created_date": CREATED,
    }


def _metadata(model_id: str, methods: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "description": {"summary": model_id},
        "dimension": 32,
        "methods": methods,
        "max_sequence_length": 4096,
    }


def test_public_chain_uses_v1_routes_and_simple_job_ids():
    session = MagicMock()
    msa_job = _job("msa-job", "/search/mmseqs2")
    prompt_job = _job("prompt-job", "/prompt/sample_msa")
    poet_job = _job("poet-job", "/models/poet/batch/embeddings")
    post_jobs = iter(
        [
            msa_job,
            prompt_job,
            poet_job,
        ]
    )

    def post(path: str, **kwargs: Any) -> MagicMock:
        response = MagicMock()
        response.json.return_value = next(post_jobs)
        return response

    poet_metadata = _metadata(
        "poet",
        [
            {
                "path": "batch/embeddings",
                "outputs": ["embeddings"],
            }
        ],
    )

    def get(path: str, **kwargs: Any) -> MagicMock:
        response = MagicMock()
        if path == f"v1/data/msa/{msa_job['job_id']}/metadata":
            response.json.return_value = {
                "msa_id": msa_job["job_id"],
                "job_id": msa_job["job_id"],
                "status": "PENDING",
                "created_at": CREATED,
                "updated_at": CREATED,
            }
        elif path == "v1/models/poet":
            response.json.return_value = poet_metadata
        else:
            raise AssertionError(f"unexpected GET {path}")
        return response

    session.post.side_effect = post
    session.get.side_effect = get

    search = SearchAPI(session).mmseqs2.expand_msa(query="ACDE")
    msa = DataAPI(session).MSA(id=search.id)
    prompt = msa.sample_prompt(replicates=1, seed=7)
    poet_embeddings = ModelsAPI(session).poet.embed(["ACDE"], prompt_id=prompt.id)

    assert [future.id for future in (msa, prompt, poet_embeddings)] == [
        "msa-job",
        "prompt-job",
        "poet-job",
    ]
    calls = session.post.call_args_list
    assert [call.args[0] for call in calls] == [
        "v1/search/mmseqs2/msa",
        "v1/data/prompts/sample_msa",
        "v1/models/poet/batch/embeddings",
    ]
    assert calls[1].kwargs["json"]["msa_id"] == "msa-job"
    assert calls[1].kwargs["json"]["seed"] == 7
    assert calls[2].kwargs["json"]["prompt_id"] == "prompt-job"
    assert "Idempotency-Key" in calls[0].kwargs["headers"]
    assert "headers" not in calls[1].kwargs
    assert "Idempotency-Key" in calls[2].kwargs["headers"]
    paths = [call.args[0] for call in calls]
    assert "v1/align/msa" not in paths
    assert "v1/prompt/sample_msa" not in paths
