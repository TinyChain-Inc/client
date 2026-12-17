from __future__ import annotations

import importlib
from typing import Any


def is_available() -> bool:
    try:
        return hasattr(backend(), "KernelHandle")
    except ImportError:
        return False


def backend() -> Any:
    try:
        return importlib.import_module("tinychain_local")
    except ImportError as error:
        raise ImportError(
            "install `tinychain-local` to use the native TinyChain backend"
        ) from error


def kernel_handle() -> Any:
    local = backend()
    if not hasattr(local, "KernelHandle"):
        raise ImportError("build tinychain-local with the local-host feature for local execution")
    return local.KernelHandle


def local_kernel(
    *, data_dir: str | None = None, workspace: str | None = None, token: object | None = None,
) -> Any:
    handle = kernel_handle()
    if workspace is None and data_dir is not None:
        workspace = f"{data_dir}-workspace"
    return handle.local(data_dir=data_dir, workspace=workspace, token=token)
