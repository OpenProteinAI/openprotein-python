"""Refresh ``tests/data/models_params.json`` from the models API.

Every listed system model's method params and outputs replace its entries.
Models the listing leaves out, and the ``fits`` schemas, are kept.

Run: ``uv run python scripts/refresh_model_params.py``.
"""

import json
from pathlib import Path
from typing import cast

from openprotein import connect
from openprotein.models import ModelMetadata, _api

FIXTURE = Path(__file__).parents[1] / "tests" / "data" / "models_params.json"


def main() -> None:
    session = connect()
    fixture = json.loads(FIXTURE.read_text())
    methods = fixture["methods"]
    for card in cast(list[ModelMetadata], _api.list_models(session, verbose=True)):
        prefix = f"{card.model_id}/"
        for key in [key for key in methods if key.startswith(prefix)]:
            del methods[key]
        for method in card.methods:
            methods[prefix + method.path] = {
                "outputs": method.outputs,
                "params": _api.get_method_params(session, card.model_id, method.path),
            }
    FIXTURE.write_text(json.dumps(fixture, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
