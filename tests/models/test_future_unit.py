"""One unit of a job, read through its results."""

import inspect
import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from requests import Response

from openprotein.errors import (
    HTTPError,
    JobFailedException,
    JobOutputsNotReady,
    TimeoutException,
)
from openprotein.jobs import Job, JobStatus
from openprotein.jobs.futures import EmbeddingFuture, Future, FutureUnit
from openprotein.prompt import PromptJob

JOB: dict[str, Any] = {
    "job_id": "job-1",
    "job_type": "/models/esm2_t33_650M_UR50D/batch/embeddings",
    "status": "RUNNING",
    "created_date": "2026-09-05T08:00:00Z",
    "unit_count": 2,
}
DEFAULT = "v1/data/results/job-1"


def _http(path: str, code: int, body: dict) -> HTTPError:
    response = Response()
    response.status_code = code
    response.url = path
    response._content = json.dumps(body).encode()
    return HTTPError(response)


class _Results:
    """Serves result reads by position; each read takes the next status.

    ``"MISSING"`` answers 404, as the server does for a position with no result.
    """

    def __init__(self, *statuses: str, error: Any = None) -> None:
        self.paths: list[str] = []
        self.statuses = list(statuses) or ["SUCCESS"]
        self.error = error

    def __call__(self, path: str, **kwargs: Any) -> MagicMock:
        self.paths.append(path)
        response = MagicMock()
        if path == DEFAULT:
            response.json.return_value = {
                "values": [],
                "next_cursor": None,
                "output": "embeddings",
            }
            return response
        if "/units/" in path:
            response.json.return_value = {
                "position": 0,
                "unit_id": "u0",
                "state": "RUNNING",
            }
            return response
        assert "/units" not in path, "units are not listed"
        position = int(path.rsplit("/", 1)[1])
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if status == "MISSING":
            raise _http(path, 404, {"detail": "result not registered"})
        if status != "SUCCESS":
            raise _http(
                path,
                409,
                {
                    "detail": f"unit {position} of job job-1 is {status}",
                    "status": status,
                    "error": self.error if status == "FAILURE" else None,
                },
            )
        response.json.return_value = {
            "position": position,
            "unit_id": f"u{position}",
            "status": "SUCCESS",
            "state": "SUCCESS",
            "value": {"inline": [1.0, 2.0]},
        }
        return response

    def reads(self, output: str = "embeddings", position: int = 0) -> int:
        return self.paths.count(f"v1/data/results/job-1/{output}/{position}")


def _unit(mock_session, results: _Results) -> FutureUnit:
    mock_session.get.side_effect = results
    return Future(mock_session, Job.model_validate(JOB)).units[0]


def test_the_snapshot_is_one_result_read(mock_session):
    results = _Results("SUCCESS")
    unit = _unit(mock_session, results)
    assert (unit.status, unit.error, unit.done()) == (JobStatus.SUCCESS, None, True)
    assert results.reads() == 1


def test_an_unfinished_unit_reports_the_refusals_status(mock_session):
    unit = _unit(mock_session, _Results("RUNNING"))
    assert (unit.status, unit.done()) == (JobStatus.RUNNING, False)
    with pytest.raises(JobOutputsNotReady, match="unit 0 of job job-1 is RUNNING"):
        unit.get()


def test_a_failed_unit_raises_failed_with_its_error(mock_session):
    unit = _unit(mock_session, _Results("FAILURE", error={"message": "boom"}))
    with pytest.raises(JobFailedException, match="unit 0 failed: boom"):
        unit.get()
    assert unit.error == {"message": "boom"}


@pytest.mark.parametrize(
    "read", [lambda u: u.get(), lambda u: u.wait(0.01)], ids=["get", "wait"]
)
def test_a_canceled_unit_raises_failed(mock_session, monkeypatch, read):
    monkeypatch.setattr("time.sleep", lambda _: None)
    unit = _unit(mock_session, _Results("CANCELED"))
    with pytest.raises(JobFailedException, match="unit 0 was canceled"):
        read(unit)


def test_a_unit_seen_failed_is_read_again(mock_session):
    unit = _unit(mock_session, _Results("FAILURE", "RUNNING", "SUCCESS"))
    with pytest.raises(JobFailedException):
        unit.get()
    with pytest.raises(JobOutputsNotReady):
        unit.get()
    assert unit.get() == [1.0, 2.0]


def test_a_read_that_succeeds_leaves_success(mock_session, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    results = _Results("PENDING", "RUNNING", "SUCCESS")
    unit = _unit(mock_session, results)
    assert unit.wait(0.01, output="annotations") == [1.0, 2.0]
    assert results.reads("annotations") == 3
    assert (unit.status, unit.done()) == (JobStatus.SUCCESS, True)
    assert results.reads() == 0


def test_refresh_reads_again(mock_session):
    unit = _unit(mock_session, _Results("RUNNING", "SUCCESS"))
    assert unit.status is JobStatus.RUNNING
    unit.refresh()
    assert unit.status is JobStatus.SUCCESS


def test_a_position_without_a_result_raises_not_found(mock_session):
    unit = _unit(mock_session, _Results("MISSING"))
    with pytest.raises(HTTPError) as raised:
        _ = unit.status
    assert raised.value.status_code == 404


def test_wait_times_out_naming_the_status(mock_session, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    unit = _unit(mock_session, _Results("RUNNING"))
    with pytest.raises(TimeoutException, match="RUNNING"):
        unit.wait(0.01, timeout=0)


def test_wait_keeps_interval_positional_and_output_keyword():
    parameters = inspect.signature(FutureUnit.wait).parameters
    assert parameters["interval"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameters["output"].kind is inspect.Parameter.KEYWORD_ONLY


def test_a_result_without_a_unit_id_decodes(mock_session):
    results = _Results("SUCCESS")
    mock_session.get.side_effect = lambda path, **kw: (
        MagicMock(json=MagicMock(return_value={"position": 0, "value": {"inline": 1}}))
        if path.endswith("/0")
        else results(path, **kw)
    )
    assert Future(mock_session, Job.model_validate(JOB)).get_item(0) == 1


def test_the_repr_names_no_default_output(mock_session):
    unit = _unit(mock_session, _Results("SUCCESS"))
    assert repr(unit) == "FutureUnit(job_id='job-1', position=0)"


def test_the_deprecated_unit_id_reads_the_unit(mock_session):
    results = _Results("SUCCESS")
    unit = _unit(mock_session, results)
    with pytest.warns(FutureWarning, match="0.23.0"):
        assert unit.unit_id == "u0"
    assert results.paths == ["v1/jobs/job-1/units/0"]


@pytest.mark.parametrize(
    "read",
    [
        lambda u: u.output,
        lambda u: u._future.unit(0, output="embeddings"),
        lambda u: EmbeddingFuture(u._future.session, u._future.job).unit(
            0, output="embeddings"
        ),
    ],
    ids=["output", "unit-output", "typed-unit-output"],
)
def test_deprecated_names_warn(mock_session, read):
    unit = _unit(mock_session, _Results("SUCCESS"))
    with pytest.warns(FutureWarning, match="0.23.0"):
        read(unit)


def test_a_failed_unit_without_an_error_raises_failed_without_a_reason(mock_session):
    unit = _unit(mock_session, _Results("FAILURE"))
    with pytest.raises(JobFailedException, match="unit 0 failed") as raised:
        unit.get()
    assert str(raised.value).endswith("unit 0 failed")


def test_a_position_entry_with_an_error_and_no_value_raises_failed(mock_session):
    results = _Results("SUCCESS")

    def handler(path: str, **kwargs: Any) -> MagicMock:
        if path == "v1/data/results/job-1/embeddings/0":
            return MagicMock(
                json=MagicMock(return_value={"position": 0, "error": "boom"})
            )
        return results(path, **kwargs)

    unit = _unit(mock_session, results)
    mock_session.get.side_effect = handler
    with pytest.raises(JobFailedException, match="boom"):
        unit.get()


@pytest.mark.parametrize(
    "read",
    [lambda u: u.get("prompt"), lambda u: u.wait(timeout=0, output="prompt")],
    ids=["get", "wait"],
)
def test_a_prompt_sampling_unit_reads_without_the_model_listing(mock_session, read):
    def handler(path: str, **kwargs: Any) -> MagicMock:
        if path != "v1/data/results/sample-1/prompt/0":
            raise AssertionError(f"unexpected GET {path}")
        return MagicMock(
            json=MagicMock(
                return_value={
                    "position": 0,
                    "unit_id": "u0",
                    "state": "SUCCESS",
                    "value": {"inline": "prompt"},
                }
            )
        )

    mock_session.get.side_effect = handler
    job = Job.create(JOB | {"job_id": "sample-1", "job_type": "/prompt/sample_msa"})
    assert isinstance(job, PromptJob)
    unit = Future(mock_session, job).unit(0)

    assert read(unit) == "prompt"
    assert not any(
        c.args[0].startswith("v1/models") for c in mock_session.get.call_args_list
    )


def test_the_output_argument_warns_once_per_construction(mock_session):
    future = Future(mock_session, Job.model_validate(JOB))
    with pytest.warns(
        FutureWarning, match="FutureUnit\\(output=\\).*0\\.23\\.0"
    ) as direct:
        unit = FutureUnit(future, 0, output="x")
    assert len(direct) == 1
    assert unit._output == "x"

    with pytest.warns(
        FutureWarning, match="Future.unit\\(output=\\).*0\\.23\\.0"
    ) as through:
        unit = future.unit(0, output="x")
    assert len(through) == 1
    assert unit._output == "x"
