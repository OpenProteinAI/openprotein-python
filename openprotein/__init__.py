"""
OpenProtein Python client.

A pythonic interface for interacting with our cutting-edge protein engineering platform.

isort:skip_file
"""

import os
from functools import cached_property
from pathlib import Path

from openprotein._version import __version__
from openprotein.data import DataAPI
from openprotein.errors import DeprecationError
from openprotein.jobs import JobsAPI
from openprotein.align import AlignAPI
from openprotein.prompt import PromptAPI
from openprotein.embeddings import EmbeddingsAPI
from openprotein.fold import FoldAPI
from openprotein.models import ModelsAPI
from openprotein.search import SearchAPI
from openprotein.svd import SVDAPI
from openprotein.umap import UMAPAPI
from openprotein.clustering import ClusteringAPI
from openprotein.predictor import PredictorAPI
from openprotein.design import DesignAPI
from openprotein.jobs import Future
from openprotein.base import APISession

__all__ = [
    "SVDAPI",
    "UMAPAPI",
    "APISession",
    "AlignAPI",
    "ClusteringAPI",
    "DataAPI",
    "DeprecationError",
    "DesignAPI",
    "EmbeddingsAPI",
    "FoldAPI",
    "Future",
    "JobsAPI",
    "ModelsAPI",
    "OpenProtein",
    "PredictorAPI",
    "PromptAPI",
    "SearchAPI",
    "__version__",
    "connect",
]


class OpenProtein(APISession):
    """
    The base class for accessing OpenProtein API functionality.
    """

    def wait(self, future: Future, *args, **kwargs):
        return future.wait(*args, **kwargs)

    wait_until_done = wait

    def load_job(self, job_id):
        return self.jobs.get(job_id=job_id)

    @cached_property
    def data(self) -> DataAPI:
        """Your stored data: assays, MSAs and prompts."""
        return DataAPI(self)

    @cached_property
    def jobs(self) -> JobsAPI:
        """
        The jobs submodule gives access to functionality for listing jobs and checking their status.
        """
        return JobsAPI(self)

    @cached_property
    def align(self) -> AlignAPI:
        """
        The Align submodule gives access to the sequence alignment capabilities by building MSAs and prompts that can be used with PoET.
        """
        return AlignAPI(self)

    @cached_property
    def prompt(self) -> PromptAPI:
        """
        The prompt submodule gives access to creating and retrieving prompts and queries used to condition PoET models.
        """
        return PromptAPI(self)

    @cached_property
    def embedding(self) -> EmbeddingsAPI:
        """
        The embedding submodule gives access to protein embedding models and their inference endpoints.
        """
        return EmbeddingsAPI(self)

    @cached_property
    def embeddings(self) -> EmbeddingsAPI:
        """Alias of ``embedding``."""
        return self.embedding

    @cached_property
    def svd(self) -> SVDAPI:
        """Fit and apply SVD projections through the SVD API."""
        return SVDAPI(self)

    @cached_property
    def umap(self) -> UMAPAPI:
        """Fit and apply UMAP projections through the UMAP API."""
        return UMAPAPI(self)

    @cached_property
    def clustering(self) -> ClusteringAPI:
        """The clustering API for fitting hierarchical clustering jobs."""
        return ClusteringAPI(self)

    @cached_property
    def predictor(self) -> PredictorAPI:
        """
        The predictor submodule gives access to training and predicting with predictors built on top of embeddings.
        """
        return PredictorAPI(self)

    @cached_property
    def design(self) -> DesignAPI:
        """
        The designer submodule gives access to functionality for designing new sequences using models from predictor train.
        """
        return DesignAPI(self)

    @cached_property
    def fold(self) -> FoldAPI:
        """
        The fold submodule gives access to functionality for folding sequences and returning PDBs.
        """
        return FoldAPI(self)

    @cached_property
    def models(self) -> "ModelsAPI":
        """
        The models submodule provides a unified entry point to all protein models.
        """
        return ModelsAPI(self)

    @cached_property
    def search(self) -> "SearchAPI":
        """
        The search submodule provides a unified entry point to platform search tools.
        """
        return SearchAPI(self)


def connect(
    username: str | None = None,
    password: str | None = None,
    backend: str | None = None,
    timeout: int = 180,
) -> OpenProtein:
    """
    Connect and create a :py:class:`OpenProtein` session.

    Parameters
    ----------
    username : str, optional
        The username of the user. If not provided, taken from the
        environment variable ``OPENPROTEIN_USERNAME`` or a
        configuration file at ``~/.openprotein/config.toml``.
    password : str, optional
        The password of the user. If not provided, taken from the
        environment variable ``OPENPROTEIN_PASSWORD`` or a
        configuration file at ``~/.openprotein/config.toml``.

    Examples
    --------
    >>> session = openprotein.connect("username", "password")
    """

    CREDENTIALS_FILE_PATH = Path.home() / ".openprotein/config.toml"
    if CREDENTIALS_FILE_PATH.exists():
        import tomli

        with open(CREDENTIALS_FILE_PATH, "rb") as f:
            file_config = tomli.load(f)
    else:
        file_config = {}
    USERNAME = os.getenv("OPENPROTEIN_USERNAME", str(file_config.get("username")))
    PASSWORD = os.getenv("OPENPROTEIN_PASSWORD", str(file_config.get("password")))
    BACKEND = os.getenv(
        "OPENPROTEIN_API_BACKEND",
        file_config.get("backend", "https://api.openprotein.ai/api/"),
    )
    return OpenProtein(
        username=username or USERNAME,
        password=password or PASSWORD,
        backend=backend or BACKEND,
        timeout=timeout,
    )
