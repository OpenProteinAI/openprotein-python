import hashlib
import threading
import time
from unittest.mock import MagicMock, patch

import pytest
import requests

import openprotein.jobs as jobs_package
from openprotein.errors import (
    APIError,
    HTTPError,
    JobFailedException,
    JobOutputsNotReady,
)
from openprotein.jobs import Future, Job, JobStatus
from openprotein.jobs import _api as jobs_wire
from openprotein.jobs._storage import ContentStorage, verified_artifact
from openprotein.jobs.jobs import JobsAPI, _JobOutput
from openprotein.jobs.schemas import _UnitRecord


@pytest.mark.parametrize(
    "name", ["get_job_output", "iter_job_outputs", "iter_job_units"]
)
def test_jobs_api_has_no_public_output_reads(name):
    """Job output reads are on the future; the jobs API has no public form of them."""
    assert not hasattr(JobsAPI, name)


def test_the_jobs_package_has_no_job_output_record():
    """The decoded output record is not part of the jobs package."""
    assert not hasattr(jobs_package, "JobOutput")
    assert "JobOutput" not in jobs_package.__all__


def test_a_future_has_no_iter_outputs():
    """A named output is read with `stream`."""
    assert not hasattr(Future, "iter_outputs")


def _page(entries, next_cursor=None):
    response = MagicMock(status_code=200)
    response.json.return_value = {"values": entries, "next_cursor": next_cursor}
    return response


def _entry(position, unit_id, value):
    return {"position": position, "unit_id": unit_id, "value": value}


def _reference(payload, codec=None):
    return {
        "byte_length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "codec": codec,
    }


class MemoryStorage:
    def __init__(self, payload):
        self.payload = payload
        self.reads = 0

    def iter_bytes(self, reference):
        self.reads += 1
        for start in range(0, len(self.payload), 7):
            yield self.payload[start : start + 7]


def test_output_page_forwards_cursor_and_limit():
    session = MagicMock()
    session.get.return_value = _page([])
    jobs_wire.job_output_page(session, "job", "embedding", cursor="opaque", limit=50)
    session.get.assert_called_once_with(
        "v1/data/results/job/embedding", params={"cursor": "opaque", "limit": 50}
    )


def test_inline_outputs_are_lazy_ordered_and_make_no_content_request():
    session = MagicMock()
    session.get.side_effect = [
        _page([_entry(0, "same", {"inline": 1})], "next"),
        _page([_entry(1, "same", {"inline": 2})]),
    ]
    iterator = JobsAPI(session)._iter_job_outputs("job", "score")
    session.get.assert_not_called()
    assert list(iterator) == [_JobOutput(0, "same", 1), _JobOutput(1, "same", 2)]
    assert session.get.call_count == 2
    assert session.get.call_args_list[1].kwargs["params"] == {"cursor": "next"}


@pytest.mark.parametrize("inline", ["nan", {"mean": 1, "variance": -1}, [1, 2]])
def test_inline_values_come_back_as_stored(inline):
    session = MagicMock()
    session.get.return_value = _page([_entry(0, "unit", {"inline": inline})])
    (output,) = JobsAPI(session)._iter_job_outputs("job", "score")
    assert output.value == inline


def _content(*chunks):
    response = MagicMock(status_code=200)
    response.__enter__.return_value = response
    response.iter_content.return_value = iter(chunks)
    return response


def _session_serving(page, content):
    """A session answering the page read, then every content read with `content`."""
    session = MagicMock()
    session.get.side_effect = lambda path, **kwargs: (
        content() if path.endswith("/content") else page
    )
    return session


def test_ref_bytes_are_read_from_the_content_route_and_verified():
    payload = b">query\nACGT\n"
    page = _page([_entry(3, "u3", {"ref": _reference(payload)})])
    session = _session_serving(page, lambda: _content(payload[:5], payload[5:]))
    (entry,) = JobsAPI(session)._iter_job_outputs("job", "msa")
    assert entry.value == payload
    assert [c.args[0] for c in session.get.call_args_list] == [
        "v1/data/results/job/msa",
        "v1/data/results/job/msa/3/content",
    ]
    assert session.get.call_args_list[1].kwargs == {"stream": True}


def test_a_position_read_reads_the_content_route_of_that_position():
    payload = b"bytes"
    session = MagicMock()
    entry = _entry(2, "u2", {"ref": _reference(payload)})
    session.get.side_effect = lambda path, **kwargs: (
        _content(payload)
        if path.endswith("/content")
        else MagicMock(status_code=200, json=lambda: entry)
    )
    assert JobsAPI(session)._get_job_output("job", 2, "out").value == payload
    assert session.get.call_args_list[-1].args == ("v1/data/results/job/out/2/content",)


def test_default_output_reads_use_the_output_the_page_names():
    payload = b"bytes"
    page = _page([_entry(0, "u0", {"ref": _reference(payload)})])
    page.json.return_value["output"] = "embeddings"
    session = _session_serving(page, lambda: _content(payload))
    (entry,) = JobsAPI(session)._iter_job_outputs("job", None)
    assert entry.value == payload
    assert session.get.call_args_list[-1].args == (
        "v1/data/results/job/embeddings/0/content",
    )


def test_a_ref_in_a_page_that_names_no_output_is_rejected():
    page = _page([_entry(0, "u0", {"ref": _reference(b"x")})])
    session = _session_serving(page, lambda: _content(b"x"))
    with pytest.raises(ValueError, match="do not name their output"):
        list(JobsAPI(session)._iter_job_outputs("job", None))


@pytest.mark.parametrize("served", [b"short", b"much longer than declared", b"wrong!!"])
def test_content_that_differs_from_its_ref_is_rejected(served):
    declared = b"exact!!"
    page = _page([_entry(0, "u0", {"ref": _reference(declared)})])
    session = _session_serving(page, lambda: _content(served))
    with pytest.raises(ValueError, match="does not match"):
        list(JobsAPI(session)._iter_job_outputs("job", "out"))


@pytest.mark.parametrize("status_code", [404, 409])
def test_a_failed_content_request_raises_the_sessions_http_error(status_code):
    payload = b"bytes"
    page = _page([_entry(0, "u0", {"ref": _reference(payload)})])
    failed = HTTPError(MagicMock(status_code=status_code, text="no", url="u"))

    def get(path, **kwargs):
        if path.endswith("/content"):
            raise failed
        return page

    session = MagicMock()
    session.get.side_effect = get
    with pytest.raises(HTTPError) as error:
        list(JobsAPI(session)._iter_job_outputs("job", "out"))
    assert error.value.status_code == status_code


def test_content_longer_than_its_ref_aborts_and_closes_the_stream():
    declared = b"exact"
    page = _page([_entry(0, "u0", {"ref": _reference(declared)})])
    response = _content(declared, b"extra", b"never read")
    session = _session_serving(page, lambda: response)
    with pytest.raises(ValueError, match="does not match"):
        list(JobsAPI(session)._iter_job_outputs("job", "out"))
    response.__exit__.assert_called_once()


def test_content_storage_uses_the_given_session_and_closes_the_stream():
    session = MagicMock()
    response = session.get.return_value
    response.__enter__.return_value = response
    response.iter_content.return_value = iter([b"con", b"tents"])
    storage = ContentStorage(session, "v1/x/content", chunk_size=3)
    assert b"".join(storage.iter_bytes({})) == b"contents"
    session.get.assert_called_once_with("v1/x/content", stream=True)
    response.iter_content.assert_called_once_with(chunk_size=3)
    response.__exit__.assert_called_once()


@pytest.mark.parametrize(
    "change,match",
    [
        ({"sha256": "0" * 64}, "digest"),
        ({"byte_length": 1}, "size"),
        ({"byte_length": 100}, "size"),
        ({"byte_length": True}, "byte_length"),
        ({"sha256": "x" * 64}, "sha256"),
    ],
)
def test_rejects_invalid_or_corrupt_reference(change, match):
    reference = _reference(b"actual content") | change
    with (
        pytest.raises(ValueError, match=match),
        verified_artifact(MemoryStorage(b"actual content"), reference),
    ):
        pytest.fail("invalid bytes became visible")


def test_incomplete_output_fails_without_polling():
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=409)
    with pytest.raises(JobOutputsNotReady) as raised:
        list(JobsAPI(session)._iter_job_outputs("job", "embeddings"))
    assert isinstance(raised.value, APIError)
    assert str(raised.value) == "output 'embeddings' of job job is not complete yet"
    session.get.assert_called_once_with("v1/data/results/job/embeddings")


def _read_error(status, content):
    response = requests.Response()
    response.status_code = status
    response.url = "v1/data/results/job/embeddings/0"
    response._content = content
    return HTTPError(response)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b'{"detail": "unit 0 of job job is FAILURE"}', "unit 0 of job job is FAILURE"),
        (b"conflict", "unit 0 of job job is not complete yet"),
        (b'{"detail": null}', "unit 0 of job job is not complete yet"),
        (b'{"detail": ""}', "unit 0 of job job is not complete yet"),
    ],
    ids=["detail", "non-json", "null-detail", "empty-detail"],
)
def test_a_refused_unit_output_read_raises_not_ready(content, message):
    session = MagicMock()
    session.get.side_effect = _read_error(409, content)
    with pytest.raises(JobOutputsNotReady) as raised:
        jobs_wire.job_output_get(session, "job", "embeddings", 0)
    assert str(raised.value) == message
    assert isinstance(raised.value.__cause__, HTTPError)
    session.get.assert_called_once_with("v1/data/results/job/embeddings/0")


@pytest.mark.parametrize("status", [404, 500])
def test_a_unit_output_read_preserves_non_conflict_errors(status):
    session = MagicMock()
    error = _read_error(status, b"read failed")
    session.get.side_effect = error
    with pytest.raises(HTTPError) as raised:
        jobs_wire.job_output_get(session, "job", "embeddings", 0)
    assert raised.value is error


def test_a_position_read_of_a_failed_unit_raises_not_ready_without_refresh():
    session = MagicMock()
    session.get.side_effect = _read_error(
        409, b'{"detail": "unit 0 of job job is FAILURE"}'
    )
    job = Job.model_validate(
        {
            "job_id": "job",
            "job_type": "/models/esm2_t33_650M_UR50D/batch/embeddings",
            "status": "RUNNING",
            "created_date": "2026-09-05T08:00:00Z",
        }
    )
    with pytest.raises(JobOutputsNotReady, match="^unit 0 of job job is FAILURE$"):
        Future(session, job).get_item(0, output="embeddings")
    session.get.assert_called_once_with("v1/data/results/job/embeddings/0")


def _unit_record(position, state="SUCCESS"):
    return {
        "position": position,
        "unit_id": f"u{position}",
        "state": state,
        "retries": 0,
        "waits_on": ["upstream"] if position else [],
        "cached": position == 0,
    }


def test_iter_job_units_yields_unit_records_paginated_by_position():
    session = MagicMock()
    first, second = MagicMock(), MagicMock()
    first.json.return_value = {
        "units": [_unit_record(0), _unit_record(1)],
        "next_position": 5,
    }
    second.json.return_value = {
        "units": [_unit_record(5)],
        "next_position": None,
    }
    session.get.side_effect = [first, second]
    units = list(JobsAPI(session)._iter_job_units("job"))
    assert [unit.position for unit in units] == [0, 1, 5]
    assert all(isinstance(unit, _UnitRecord) for unit in units)
    assert units[0].status is JobStatus.SUCCESS
    assert not hasattr(units[0], "waits_on")
    session.get.assert_any_call("v1/jobs/job/units", params={"after_position": 5})


class _SlowContent:
    """Serves each content read slower for earlier positions."""

    def __init__(self, delays):
        self.delays = delays
        self.running = 0
        self.most = 0
        self.lock = threading.Lock()

    def get(self, path, **kwargs):
        position = int(path.split("/")[-2])
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)
        time.sleep(self.delays[position])
        with self.lock:
            self.running -= 1
        return _content(str(position).encode())


def test_ref_outputs_download_concurrently_and_arrive_in_position_order():
    count = 40
    entries = [
        _entry(position, f"u{position}", {"ref": _reference(str(position).encode())})
        for position in range(count)
    ]
    pages = iter([_page(entries[:25], "next"), _page(entries[25:])])
    slow = _SlowContent([0.02 * (count - i) / count for i in range(count)])
    session = MagicMock()
    session.get.side_effect = lambda path, **kwargs: (
        slow.get(path) if path.endswith("/content") else next(pages)
    )
    outputs = list(JobsAPI(session)._iter_job_outputs("job", "embeddings"))
    assert [output.position for output in outputs] == list(range(count))
    assert [output.value for output in outputs] == [
        str(position).encode() for position in range(count)
    ]
    assert slow.most > 1


def _emitted_page(entries, next_cursor, complete=False):
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "values": entries,
        "next_cursor": next_cursor,
        "complete": complete,
    }
    return response


def test_an_emitted_output_read_ends_at_the_items_registered_now():
    session = MagicMock()
    session.get.side_effect = [
        _emitted_page(
            [_entry(0, "u", {"inline": 0}), _entry(1, "u", {"inline": 1})], "c1"
        ),
        _emitted_page([], "c1"),
    ]
    outputs = list(JobsAPI(session)._iter_job_outputs("job", "losses"))
    assert [output.value for output in outputs] == [0, 1]
    assert session.get.call_count == 2


def test_following_yields_each_item_before_waiting_until_complete():
    session = MagicMock()
    session.get.side_effect = [
        _emitted_page([_entry(0, "u", {"inline": 0})], "c1"),
        _emitted_page([], "c1"),
        _emitted_page([_entry(1, "u", {"inline": 1})], "c2"),
        _emitted_page([], None, complete=True),
    ]
    with patch("openprotein.jobs.jobs.time.sleep") as sleep:
        stream = JobsAPI(session)._iter_job_outputs(
            "job", "losses", follow=True, interval=7
        )
        assert next(stream).value == 0
        sleep.assert_not_called()
        assert [output.value for output in stream] == [1]
    sleep.assert_called_once_with(7)
    cursors = [
        call.kwargs.get("params", {}).get("cursor")
        for call in session.get.call_args_list
    ]
    assert cursors == [None, "c1", "c1", "c2"]


def test_a_failed_emitted_item_raises_with_its_error():
    session = MagicMock()
    session.get.return_value = _emitted_page(
        [_entry(0, "u", None) | {"error": "digest mismatch"}], None, complete=True
    )
    with pytest.raises(JobFailedException) as raised:
        list(JobsAPI(session)._iter_job_outputs("job", "embeddings"))
    assert raised.value.job_id == "job"
    assert (
        raised.value.failure_message == "output at position 0 failed: digest mismatch"
    )


@pytest.mark.parametrize("position", [-1, "0", True])
def test_an_invalid_output_position_is_a_value_error(position):
    with pytest.raises(ValueError, match="nonnegative integer"):
        JobsAPI(MagicMock())._decode_job_output(
            "job",
            "out",
            {"position": position, "unit_id": "u", "value": {"inline": 1}},
        )


def test_a_final_output_page_without_successes_keeps_reading():
    session = MagicMock()
    session.get.side_effect = [
        _page([], "100"),
        _page([_entry(100, "u100", {"inline": 1})]),
    ]
    outputs = list(JobsAPI(session)._iter_job_outputs("job", "score"))
    assert [output.position for output in outputs] == [100]
