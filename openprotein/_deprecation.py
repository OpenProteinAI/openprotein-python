"""Helper for deprecating public interfaces."""

import importlib
import pkgutil
import sys
import warnings
from collections.abc import Callable
from types import ModuleType
from typing import Any


def warn_deprecated(
    name: str,
    use: str,
    *,
    since: str,
    removed_in: str,
    stacklevel: int = 3,
) -> None:
    """
    Warn that a public interface is deprecated.

    The default ``stacklevel`` points the warning at the caller of the
    deprecated function that calls this helper.

    Parameters
    ----------
    name : str
        Name of the deprecated interface.
    use : str
        The replacement, already formatted for display.
    since : str
        Version the interface was deprecated in.
    removed_in : str
        Earliest version the interface may be removed in.
    stacklevel : int, default=3
        Stack level passed to `warnings.warn`.
    """
    warnings.warn(
        f"`{name}` is deprecated since {since} and may be removed as early as "
        f"{removed_in}. Use {use}.",
        FutureWarning,
        stacklevel=stacklevel,
    )


def alias_package(
    old: str, new: ModuleType, *, since: str, removed_in: str
) -> Callable[[str], Any]:
    """
    Alias a package under a deprecated name.

    Warns once when the old package is imported, then registers every
    submodule of `new` in `sys.modules` under the old name, so the old
    submodule paths resolve to the same module objects. Call it from the body
    of the old package's ``__init__``.

    Parameters
    ----------
    old : str
        Dotted name of the deprecated package.
    new : ModuleType
        The package that replaces it.
    since : str
        Version the old name was deprecated in.
    removed_in : str
        Earliest version the old name may be removed in.

    Returns
    -------
    Callable[[str], Any]
        A module ``__getattr__`` for the old package. It warns and returns the
        object for each name in ``new.__all__`` and each submodule of `new`,
        and raises `AttributeError` for any other name.
    """
    warn_deprecated(
        old,
        f"`{new.__name__}`",
        since=since,
        removed_in=removed_in,
        stacklevel=4,
    )
    submodules = {module.name for module in pkgutil.iter_modules(new.__path__)}
    for name in submodules:
        sys.modules[f"{old}.{name}"] = importlib.import_module(f"{new.__name__}.{name}")

    def __getattr__(name: str) -> Any:
        if name not in new.__all__ and name not in submodules:
            raise AttributeError(f"module {old!r} has no attribute {name!r}")
        warn_deprecated(
            f"{old}.{name}",
            f"`{new.__name__}.{name}`",
            since=since,
            removed_in=removed_in,
        )
        return getattr(new, name)

    return __getattr__


def renamed_keyword(
    kwargs: dict[str, Any],
    method: str,
    old: str,
    new: str,
    value: Any,
    *,
    since: str,
    removed_in: str,
) -> Any:
    """
    Resolve a keyword argument that was renamed, warning if the old name is used.

    Call it from the public method so the warning points at that method's caller.

    Parameters
    ----------
    kwargs : dict
        The method's ``**kwargs``. The old keyword is removed from it.
    method : str
        Name of the method, for the warning.
    old, new : str
        The deprecated and current keyword names.
    value : Any
        The value passed under the current name.
    since : str
        Version the old name was deprecated in.
    removed_in : str
        Earliest version the old name may be removed in.

    Returns
    -------
    Any
        The value to use under the current name.

    Raises
    ------
    TypeError
        If both names are given.
    """
    if old not in kwargs:
        return value
    warn_deprecated(
        f"{method}({old}=...)",
        f"`{method}({new}=...)`",
        since=since,
        removed_in=removed_in,
        stacklevel=4,
    )
    if value is not None:
        raise TypeError(f"pass {new}, not both {new} and {old}")
    return kwargs.pop(old)
