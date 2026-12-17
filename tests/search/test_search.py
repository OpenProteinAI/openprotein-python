"""The search API: the MSA search operation and the MSA handle it returns."""

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from openprotein.data.msa import MSA
from openprotein.errors import HTTPError, JobFailedException
from openprotein.jobs import Future, Job
from openprotein.search import (
    MsaMode,
    MSASearchFuture,
    PairMode,
    SearchAPI,
    SearchJob,
)
from openprotein.search.api import _mmseqs2_msa_post

QUERY = "MKTAYIAK"

JOB: dict[str, Any] = {
    "job_id": "e0b1c3d4-0000-4000-8000-000000000003",
    "job_type": "/search/mmseqs2",
    "status": "PENDING",
    "created_date": "2026-09-05T08:00:00Z",
    "args": {"query": QUERY},
}


def _respond(mock: MagicMock, payload: object, status_code: int = 200) -> None:
    mock.return_value.status_code = status_code
    mock.return_value.json.return_value = payload


@pytest.fixture
def search_api(mock_session) -> SearchAPI:
    return SearchAPI(mock_session)


def _mock_job(mock_session) -> None:
    _respond(mock_session.post, JOB, status_code=202)


def test_mmseqs2_expand_msa_posts_only_the_query_when_options_are_omitted(
    search_api, mock_session
):
    """Unset modes are omitted rather than sent as null."""
    _mock_job(mock_session)

    search_api.mmseqs2.expand_msa(query=QUERY)

    call = mock_session.post.call_args
    assert call.args == ("v1/search/mmseqs2/msa",)
    assert call.kwargs["json"] == {"query": QUERY}
    assert call.kwargs["headers"]["Idempotency-Key"]


def test_mmseqs2_expand_msa_posts_the_given_modes(search_api, mock_session):
    _mock_job(mock_session)

    search_api.mmseqs2.expand_msa(
        query=QUERY,
        msa_mode=MsaMode.MMSEQS2_UNIREF,
        pair_mode=PairMode.PAIRED,
    )

    call = mock_session.post.call_args
    assert call.args == ("v1/search/mmseqs2/msa",)
    assert call.kwargs["json"] == {
        "query": QUERY,
        "msa_mode": "mmseqs2_uniref",
        "pair_mode": "paired",
    }
    assert call.kwargs["headers"]["Idempotency-Key"]


def test_mmseqs2_expand_msa_rejects_an_unknown_mode_without_a_request(
    search_api, mock_session
):
    with pytest.raises(ValueError):
        search_api.mmseqs2.expand_msa(query=QUERY, msa_mode="not-a-real-mode")

    mock_session.post.assert_not_called()


@pytest.mark.parametrize("status", ["PENDING", "SUCCESS", "FAILURE"])
def test_mmseqs2_expand_msa_returns_the_search_future_without_reading(
    search_api, mock_session, status
):
    _respond(mock_session.post, JOB | {"status": status}, status_code=202)

    future = search_api.mmseqs2.expand_msa(query=QUERY)

    assert isinstance(future, MSASearchFuture)
    assert (future.id, future.status.value) == (JOB["job_id"], status)
    mock_session.get.assert_not_called()


def test_mmseqs2_msa_post_returns_the_job(mock_session):
    _respond(mock_session.post, JOB, status_code=202)

    assert _mmseqs2_msa_post(mock_session, query=QUERY) == JOB


def test_mmseqs2_msa_post_retries_the_same_body_on_425(mock_session, monkeypatch):
    monkeypatch.setattr("openprotein.jobs._submission.time.sleep", lambda _: None)
    pending = MagicMock()
    pending.status_code = 425
    pending.headers = {"Retry-After": "0"}
    mock_session.post.side_effect = [
        HTTPError(pending),
        MagicMock(**{"json.return_value": JOB}),
    ]

    job = _mmseqs2_msa_post(mock_session, query=QUERY)

    assert job["job_id"] == JOB["job_id"]
    calls = mock_session.post.call_args_list
    assert calls[0].kwargs["json"] == calls[1].kwargs["json"]
    assert calls[0].kwargs["headers"] == calls[1].kwargs["headers"]


def test_search_payload_still_resolves_to_the_generic_future(mock_session):
    restored = Future.create(session=mock_session, response=dict(JOB))
    assert isinstance(restored, Future)


def _download_response(
    status_code: int,
    content: bytes = b"",
    payload: dict | None = None,
    headers: dict | None = None,
) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.content = content
    response.json.return_value = payload or {}
    response.headers = headers or {}
    return response


def test_get_raises_on_a_404_carrying_the_jobs_status(mock_session):
    response = _download_response(
        404, payload={"status": "FAILURE", "failure_summary": "no candidate hits"}
    )
    mock_session.get.side_effect = HTTPError(response)

    future = MSASearchFuture(session=mock_session, job=Job.create(JOB))

    with pytest.raises(HTTPError) as excinfo:
        future.get()
    assert excinfo.value.status_code == 404


def test_get_raises_on_409_for_a_multi_unit_job(mock_session):
    response = _download_response(409, payload={"detail": "not a single-MSA job"})
    mock_session.get.side_effect = HTTPError(response)

    future = MSASearchFuture(session=mock_session, job=Job.create(JOB))

    with pytest.raises(HTTPError) as excinfo:
        future.get()
    assert excinfo.value.status_code == 409


def test_get_reads_the_searched_msa_row(mock_session):
    metadata = {
        "msa_id": JOB["job_id"],
        "source_format": "a3m",
        "num_sequences": 3,
        "num_match_columns": 8,
        "has_insertions": False,
        "created_at": "2026-09-05T08:00:00Z",
        "updated_at": "2026-09-05T08:00:00Z",
    }
    mock_session.get.return_value = _download_response(200, payload=metadata)

    future = MSASearchFuture(session=mock_session, job=Job.create(JOB))

    msa = future.get()
    assert isinstance(msa, MSA) and msa.num_sequences == 3
    mock_session.get.assert_called_once_with(f"v1/data/msa/{JOB['job_id']}/metadata")


def test_mmseqs2_expand_msa_tracks_a_job_another_service_ran(search_api, mock_session):
    _respond(mock_session.post, JOB | {"job_type": "/align/align"}, status_code=202)

    future = search_api.mmseqs2.expand_msa(query=QUERY)

    assert isinstance(future, MSASearchFuture)
    assert not isinstance(future.job, SearchJob)
    assert future.id == JOB["job_id"]


def test_a_search_job_loads_as_a_search_future(mock_session):
    _respond(mock_session.get, JOB)

    future = Future.create(session=mock_session, job_id=JOB["job_id"])

    assert isinstance(future, MSASearchFuture)
    assert isinstance(future.job, SearchJob)


def test_search_records_keep_the_search_future(mock_session):
    job = Job.create(
        {
            "job_id": "e0b1c3d4-0000-4000-8000-00000000000a",
            "job_type": "/search/mmseqs2",
            "status": "PENDING",
            "created_date": "2026-10-21T08:00:00Z",
        }
    )

    assert type(job) is SearchJob
    assert type(Future.create(mock_session, job=job)) is MSASearchFuture
    assert type(MSASearchFuture(mock_session, job)) is MSASearchFuture
    assert type(MSASearchFuture.create(mock_session, job=job)) is MSASearchFuture
    mock_session.get.assert_not_called()


def test_a_search_future_builds_its_units_from_the_unit_count(mock_session):
    job = Job.create(JOB | {"unit_count": 1})

    future = MSASearchFuture(mock_session, job)

    assert [unit.position for unit in future.units] == [0]
    mock_session.get.assert_not_called()


@pytest.mark.parametrize("job_type", ["/search/mmseqs2", "/align/align"])
def test_waiting_on_a_canceled_search_future_raises_for_any_job_type(
    mock_session, job_type
):
    """A search future raises on a canceled job of any type."""
    payload = JOB | {"job_type": job_type}
    mock_session.get.return_value.json.return_value = payload | {"status": "CANCELED"}
    future = MSASearchFuture(mock_session, Job.create(payload | {"status": "RUNNING"}))

    with (
        patch("time.sleep"),
        patch.object(MSASearchFuture, "_get") as read,
        pytest.raises(JobFailedException, match="canceled"),
    ):
        future.wait(interval=0)
    read.assert_not_called()
