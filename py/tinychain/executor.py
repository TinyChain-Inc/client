from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Optional, get_origin

from .auth import _header_pairs, _request_headers
from .opref import OpRef
from .ref import Ref
from .uri import URI, uri

if TYPE_CHECKING:
    from tinychain_local import StateHandle

    from .host import Host
    from .state.base import State

_executors: contextvars.ContextVar[tuple[Executor, ...]] = contextvars.ContextVar(
    "tinychain_executors", default=()
)


@dataclass(slots=True)
class Executor:
    kernel: object | None = None
    bearer_token: Optional[str] = None
    headers: Optional[Iterable[tuple[str, str]]] = None
    mode: str = "eager"
    remote: "Host | None" = field(default=None, repr=False, compare=False, kw_only=True)

    def __post_init__(self):
        if self.headers:
            self.headers = _header_pairs((name.lower(), value) for name, value in self.headers)
        else:
            self.headers = ()

    def __enter__(self) -> "Executor":
        _executors.set((*_executors.get(), self))
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        stack = _executors.get()
        if not stack or stack[-1] is not self:
            raise RuntimeError("TinyChain backend scopes must exit in order")
        _executors.set(stack[:-1])

    def is_eager(self) -> bool:
        return self.mode == "eager"

    def dispatch(
        self,
        method: str,
        path: str,
        *,
        headers: Optional[Iterable[tuple[str, str]]] = None,
        body: Any = None,
    ) -> StateHandle | None:
        if self.kernel is None:
            raise RuntimeError("no local kernel configured for dispatch; set `kernel=` in tc.backend(...)")

        fields = _request_headers(headers, self.bearer_token, self.headers)
        return self.kernel.request(method, path, headers=fields, body=body)

    def execute(self, opref: OpRef | Ref | State) -> object:
        """Execute a deferred call using this backend's routing and credentials."""
        return _execute(opref, self._send)

    def _send(self, method, path, *, body, headers, typed):
        remote = self._route_remote(path)
        if remote is not None:
            # Only the destination Host can supply default credentials.
            return remote._send(
                method,
                path,
                body=body,
                headers=headers,
                typed=typed,
                defaults=(field for field in self.headers if field[0] != "authorization"),
            )

        result = self.dispatch(method, path, body=body, headers=headers)
        return None if result is None else result.value(typed)

    def _route_remote(self, path: str) -> Host | None:
        if "://" not in path:
            return None

        if self.remote is None:
            parsed = URI.parse(path)
            authority = parsed.authority()
            assert authority is not None
            origin = f"{parsed.scheme}://{authority}"
            from .host import Host

            self.remote = Host(origin)

        return self.remote


def current() -> "Executor":
    executor = try_current()
    if executor is None:
        raise RuntimeError("no active TinyChain executor (use `with tc.backend(...):`)")
    return executor


def try_current() -> "Executor | None":
    stack = _executors.get()
    return stack[-1] if stack else None


def backend(
    kernel: object | None = None,
    *,
    token: object | None = None,
    remote: Host | None = None,
    headers: Optional[Iterable[tuple[str, str]]] = None,
    mode: str = "eager",
) -> Executor:
    if mode not in {"eager", "deferred"}:
        raise ValueError("backend mode must be 'eager' or 'deferred'")

    from .auth import bearer_token

    return Executor(
        kernel=kernel,
        bearer_token=bearer_token(token),
        remote=remote,
        headers=headers,
        mode=mode,
    )


def execute(op: OpRef | Ref | State, *, executor: Executor | None = None) -> object:
    """Execute a deferred call on the supplied or currently active backend."""
    return (executor or try_current() or Executor()).execute(op)


def _execute(op: OpRef | Ref | State, send) -> object:
    from .state import Map, OpRef as NativeOpRef, Tuple, Value
    from .state.base import State, form_of

    expected = op._operation_result_type() if isinstance(op, State) else None
    expected = get_origin(expected) or expected
    request = form_of(op)
    if isinstance(request, NativeOpRef):
        required = set()
        request.requires(required)
        if required:
            raise ValueError("cannot execute an unbound symbolic operation")
        request = OpRef(request.method, request.subject, body=request._argument_form())
    elif isinstance(request, Ref):
        request = request.op
    if not isinstance(request, OpRef):
        raise TypeError(f"expected OpRef or Ref, got {type(request).__name__}")

    if request.path.startswith("$"):
        raise ValueError("cannot execute an unbound symbolic operation")

    typed = expected is not None and issubclass(expected, (Value, Map, Tuple)) and expected._inherits_native_kind()
    value = send(request.method, request.path, body=request.body, headers=request.headers, typed=typed)
    if (
        expected is not None
        and isinstance(value, State)
        and expected is not type(value)
        and issubclass(expected, type(value))
        and uri(expected) == uri(type(value))
    ):
        return expected._from_form(value._form)
    return value
