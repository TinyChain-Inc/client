from __future__ import annotations

import pathlib

from .library import Library, install


def with_library(
    library: Library,
    *,
    data_dir: pathlib.Path,
    workspace: pathlib.Path | None = None,
    token: object,
) -> "object":
    """
    Create a local kernel and install a Library or Service definition.

    Dependency authorities are part of the references compiled into that
    definition; no adapter-local routing table is constructed. Use the returned
    kernel as a context manager, or call shutdown() after consuming or dropping
    unfinished results.
    """
    from . import _local

    kernel = _local.local_kernel(
        data_dir=str(data_dir), workspace=None if workspace is None else str(workspace), token=token
    )
    try:
        install(library, kernel=kernel, token=token)
    except BaseException:
        kernel.shutdown()
        raise
    return kernel
