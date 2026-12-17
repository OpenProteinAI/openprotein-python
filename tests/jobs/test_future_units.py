"""A job's units come from its unit count."""

from typing import Any

import pytest

from openprotein.errors import APIError
from openprotein.jobs import Job
from openprotein.jobs.futures import Future

JOB: dict[str, Any] = {
    "job_id": "job-1",
    "job_type": "/models/esm2_t33_650M_UR50D/batch/embeddings",
    "status": "RUNNING",
    "created_date": "2026-09-05T08:00:00Z",
}


def test_units_come_from_the_count_without_a_request(mock_session):
    future = Future(mock_session, Job.model_validate(JOB | {"unit_count": 3}))
    assert [(u.job_id, u.position) for u in future.units] == [
        ("job-1", 0),
        ("job-1", 1),
        ("job-1", 2),
    ]
    assert future.units is future.units
    mock_session.get.assert_not_called()


def test_a_job_without_a_count_has_no_units(mock_session):
    future = Future(mock_session, Job.model_validate(JOB))
    with pytest.raises(APIError, match="does not report how many units"):
        _ = future.units
    mock_session.get.assert_not_called()
