import pytest

from openprotein import errors


def test_not_prepared_is_deprecated_and_left_out_of_the_errors_surface():
    with pytest.warns(FutureWarning, match="0.23.0"):
        not_prepared = errors.NotPrepared
    error = not_prepared("job-1")

    assert error.job_id == "job-1"
    assert "job-1" in str(error)
    assert "NotPrepared" not in errors.__all__


def test_an_unknown_errors_name_raises_attribute_error():
    with pytest.raises(AttributeError):
        errors.NoSuchError  # noqa: B018
