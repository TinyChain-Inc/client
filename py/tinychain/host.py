"""Lightweight HTTP host client for TinyChain."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional

from .auth import _request_headers, bearer_token as _bearer_token
from .executor import _execute
from .opref import OpRef
from .ref import Ref
from .uri import URI, uri

if TYPE_CHECKING:
    from .state.base import State


class Host:
    """A TinyChain HTTP host with one deadline per request and response stream."""

    def __init__(
        self,
        address: str,
        *,
        token: object | None = None,
        max_materialization_bytes: int = 64 * 1024 * 1024,
        timeout: float = 3.0,
    ):
        if "://" not in address:
            raise ValueError(f"host address missing protocol: {address}")
        self.__uri__ = URI.parse(address)
        if self.__uri__.path:
            raise ValueError(
                f"Host address should not include a path: {self.__uri__.path}"
            )
        self._bearer_token = _bearer_token(token)
        from . import _local

        transport = getattr(_local.backend(), "HttpTransport", None)
        if transport is None:
            raise ImportError("build tinychain-local with the http-client feature for HTTP execution")
        self._transport = transport(max_materialization_bytes, timeout)

    def __repr__(self) -> str:
        return f"host at {self.__uri__}"

    def link(self, path: object) -> URI:
        if isinstance(path, URI):
            target = path
        else:
            if isinstance(path, str) and "?" in path:
                from tinychain_local import _check_request_target

                _check_request_target(path)
            target = uri(path)
            if not isinstance(target, URI):
                raise TypeError("expected a URI path for HTTP host link")

        if target.host is not None:
            return target

        return target.with_authority(self.__uri__)

    def execute(self, opref: OpRef | Ref | State) -> object:
        """Execute a deferred call using this Host for relative paths."""
        return _execute(opref, self._send)

    def url(self, target: object, route: str | None = None) -> str:
        target_uri = self.link(target)
        if route:
            target_uri = target_uri.child(route)
        return target_uri.absolute()

    def request(
        self,
        method: str,
        path: object,
        *,
        body: object | None = None,
        headers: Optional[Iterable[tuple[str, str]]] = None,
    ) -> object:
        return self._send(method, path, body=body, headers=headers)

    def _send(
        self,
        method: str,
        path: object,
        *,
        body: object | None,
        headers: Iterable[tuple[str, str]] | None,
        typed: bool = False,
        defaults: Iterable[tuple[str, str]] = (),
    ) -> object:
        target = self.link(path)
        token = self._bearer_token if _origin_key(target) == _origin_key(self.__uri__) else None
        return self._transport.request(
            method.upper(),
            target.absolute(),
            _request_headers(headers, token, defaults),
            body,
            typed,
        )


def _origin_key(value: URI) -> tuple[str | None, str | None, int | None]:
    port = value.port if value.port is not None else {"http": 80, "https": 443}.get(value.scheme)
    return value.scheme, value.host.lower() if value.host is not None else None, port
