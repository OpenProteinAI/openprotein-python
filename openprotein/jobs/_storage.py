"""Stored-byte reads through the platform session, verified against their refs."""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, BinaryIO, Protocol

from openprotein.base import APISession

__all__ = [
    "ArtifactStorage",
    "ContentStorage",
    "verified_artifact",
]


class ArtifactStorage(Protocol):
    """Injectable source of the bytes a stored-value reference names."""

    def iter_bytes(self, reference: Mapping[str, Any]) -> Iterator[bytes]: ...


class ContentStorage:
    """Stream a stored value's bytes from an API ``/content`` route.

    The request goes through the platform session, with its bearer
    authentication and token refresh.
    """

    def __init__(
        self, session: APISession, path: str, *, chunk_size: int = 1024 * 1024
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.session = session
        self.path = path
        self.chunk_size = chunk_size

    def iter_bytes(self, reference: Mapping[str, Any]) -> Iterator[bytes]:
        with self.session.get(self.path, stream=True) as response:
            yield from response.iter_content(chunk_size=self.chunk_size)


@contextmanager
def verified_artifact(
    storage: ArtifactStorage, reference: Mapping[str, Any]
) -> Iterator[BinaryIO]:
    """Spool without a total-size ceiling and verify the entire content digest.

    Only a fixed-size transfer buffer is kept in memory. Response headers such
    as Content-Length or ETag do not substitute for the full-content SHA-256.
    """
    size, digest = reference.get("byte_length"), reference.get("sha256")
    if type(size) is not int or size < 0:
        raise ValueError("job output ref has an invalid byte_length")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("job output ref has an invalid sha256")
    actual_size = 0
    hasher = hashlib.sha256()
    with tempfile.TemporaryFile(mode="w+b") as spool:
        for chunk in storage.iter_bytes(reference):
            actual_size += len(chunk)
            if actual_size > size:
                raise ValueError(
                    "downloaded job output size does not match its reference"
                )
            hasher.update(chunk)
            spool.write(chunk)
        if actual_size != size:
            raise ValueError("downloaded job output size does not match its reference")
        if hasher.hexdigest() != digest:
            raise ValueError(
                "downloaded job output digest does not match its reference"
            )
        spool.seek(0)
        yield spool
