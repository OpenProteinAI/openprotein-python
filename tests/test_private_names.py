"""Helper types have private names."""

import importlib
from typing import TypeVar


def test_estimators_have_no_public_type_variables():
    estimators = importlib.import_module("openprotein.models.estimators")

    assert not hasattr(estimators, "F")
    assert not hasattr(estimators, "H")


def test_jobs_futures_keeps_exactly_its_shipped_type_variables():
    futures = importlib.import_module("openprotein.jobs.futures")
    public = {
        name
        for name, value in vars(futures).items()
        if isinstance(value, TypeVar) and not name.startswith("_")
    }
    assert public == {"F", "V", "K"}
