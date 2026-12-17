from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import chain
from typing import Any, Generic, Iterable, TypeVar

from .auth import _header_pairs


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class OpRef(Generic[T]):
    __hash__ = None

    method: str
    path: str
    headers: tuple[tuple[str, str], ...] = ()
    body: Any = None

    def __post_init__(self):
        path = str(self.path)
        if not path:
            raise ValueError("OpRef path must be non-empty")

        object.__setattr__(self, "path", path)
        object.__setattr__(self, "headers", _header_pairs(self.headers))

    def with_headers(self, headers: Iterable[tuple[str, str]] | None) -> OpRef[T]:
        return replace(self, headers=chain(self.headers, headers)) if headers else self

    def with_body(self, body: Any) -> OpRef[T]:
        return replace(self, body=body)


def get(path: object, *, headers: Iterable[tuple[str, str]] | None = None, body: Any = None) -> OpRef[Any]:
    return OpRef("GET", str(path), headers or (), body)


def put(path: object, *, headers: Iterable[tuple[str, str]] | None = None, body: Any = None) -> OpRef[Any]:
    return OpRef("PUT", str(path), headers or (), body)


def post(path: object, *, headers: Iterable[tuple[str, str]] | None = None, body: Any = None) -> OpRef[Any]:
    return OpRef("POST", str(path), headers or (), body)


def delete(path: object, *, headers: Iterable[tuple[str, str]] | None = None, body: Any = None) -> OpRef[Any]:
    return OpRef("DELETE", str(path), headers or (), body)
