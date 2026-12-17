"""Test the Future classes for the predictor domain."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from openprotein.predictor.prediction import PredictionResultFuture
from openprotein.predictor.validate import CVResultFuture

SCORES = (np.array([1.0, 2.0]), np.array([1.1, 2.1]), np.array([0.1, 0.2]))


def test_prediction_result_future_get(mock_session: MagicMock):
    """Test the get() method of PredictionResultFuture."""
    mock_job = MagicMock()
    mock_job.job_id = "job-123"
    future = PredictionResultFuture(session=mock_session, job=mock_job)

    with (
        patch(
            "openprotein.predictor.api.predictor_predict_get_batched_result"
        ) as mock_get_result,
        patch(
            "openprotein.predictor.api.decode_predict", return_value=(1, 2)
        ) as mock_decode,
    ):
        mu, var = future.get()
        mock_get_result.assert_called_once_with(mock_session, "job-123")
        mock_decode.assert_called_once()
        assert mu == 1
        assert var == 2


def test_cv_result_future_get_returns_y_mu_and_var(mock_session: MagicMock):
    mock_job = MagicMock()
    mock_job.job_id = "job-456"
    future = CVResultFuture(session=mock_session, job=mock_job)

    with (
        patch("openprotein.predictor.api.predictor_crossvalidate_get") as mock_get_cv,
        patch("openprotein.predictor.api.decode_crossvalidate", return_value=SCORES),
    ):
        y, mu, var = future.get()

    mock_get_cv.assert_called_with(mock_session, "job-456")
    np.testing.assert_array_equal(y, SCORES[0])
    np.testing.assert_array_equal(mu, SCORES[1])
    np.testing.assert_array_equal(var, SCORES[2])


def test_cv_result_future_wait_returns_y_mu_and_var(mock_session: MagicMock):
    mock_job = MagicMock()
    mock_job.job_id = "job-789"
    future = CVResultFuture(session=mock_session, job=mock_job)

    with (
        patch("openprotein.jobs.futures.time.sleep"),
        patch.object(future, "_wait_job", return_value=mock_job),
        patch("openprotein.predictor.api.predictor_crossvalidate_get"),
        patch("openprotein.predictor.api.decode_crossvalidate", return_value=SCORES),
    ):
        assert future.wait() == SCORES


def _decode(csv_bytes: bytes):
    from openprotein.predictor import api

    return api.decode_crossvalidate(csv_bytes)


def test_decode_crossvalidate_returns_y_mu_and_var():
    y, mu, var = _decode(
        b"row_index,sequence,measurement_name,y,y_mu,y_var,fold\n"
        b"0,AAAA,p1,1.0,1.1,0.1,0\n"
        b"1,CCCC,p1,2.0,2.1,0.2,1\n"
    )
    np.testing.assert_allclose(y, [1.0, 2.0])
    np.testing.assert_allclose(mu, [1.1, 2.1])
    np.testing.assert_allclose(var, [0.1, 0.2])


def test_decode_crossvalidate_reads_the_ensemble_score_of_an_ensemble_result():
    _, mu, var = _decode(
        b'row_index,sequence,measurement_name,y,"e:ens:p1:y_mu","e:ens:p1:y_var",'
        b'"c:child:p1:y_mu","c:child:p1:y_var",fold\n'
        b"0,AAAA,p1,1.0,1.1,0.1,1.15,0.11,0\n"
        b"1,CCCC,p1,2.0,2.1,0.2,2.15,0.21,1\n"
    )
    np.testing.assert_allclose(mu, [1.1, 2.1])
    np.testing.assert_allclose(var, [0.1, 0.2])


def test_decode_crossvalidate_reads_excluded_rows_as_nan():
    _, mu, var = _decode(
        b"row_index,sequence,measurement_name,y,y_mu,y_var,fold\n"
        b"0,AAAA,p1,1.0,1.1,0.1,0\n"
        b"1,CCCC,p1,2.0,,,-1\n"
        b"2,GGGG,p1,3.0,3.1,0.3,1\n"
    )
    assert np.isnan(mu[1]) and np.isnan(var[1])
    assert not np.isnan(mu[[0, 2]]).any()


def test_decode_crossvalidate_reads_results_with_no_fold_column():
    _, mu, _ = _decode(
        b"row_index,sequence,measurement_name,y,y_mu,y_var\n0,AAAA,p1,1.0,1.1,0.1\n"
    )
    np.testing.assert_allclose(mu, [1.1])


def test_decode_crossvalidate_refuses_a_short_row():
    from openprotein.errors import APIError

    with pytest.raises(APIError, match="expected at least 6 columns"):
        _decode(b"row_index,sequence,measurement_name,y,y_mu,y_var\n0,AAAA,p1,1.0\n")
