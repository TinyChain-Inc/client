from __future__ import annotations

import pytest

import tinychain as tc
import tinychain.host as tc_host
from tinychain.executor import try_current
from tinychain.library import compile_ir

from .support import inspect_ir


class _StateHandle:
    def __init__(self, payload: object):
        self._payload = payload

    def value(self, _typed=False):
        return self._payload


class _Kernel:
    def __init__(self):
        self.dispatched: list[tuple[str, str, object, object | None]] = []

    def request(self, method, path, *, headers=None, body=None):
        self.dispatched.append((method, path, headers, body))
        return _StateHandle("ok")


class _Remote:
    def __init__(self):
        self.calls: list[tuple[str, str, object | None, list[tuple[str, str]]]] = []

    def _send(self, method: str, path: object, *, body, headers, **_):
        self.calls.append((method, str(path), body, list(headers or ())))
        return {"remote": "ok"}


def _token(value: str) -> tc.auth.SignedBearerToken:
    return tc.auth.SignedBearerToken(
        host="http://127.0.0.1:8702",
        actor_id="test",
        alg="falcon512",
        public_key_b64="pub",
        bearer_token=value,
    )


def test_stub_route_dispatch():
    kernel = _Kernel()

    class A(tc.Library):
        publisher = "example-devco"
        resource_name = "a"
        version = "0.1.0"

        @tc.get
        def hello(self):
            ...

    a = A()

    with tc.backend(mode="deferred"):
        op = a.hello()
        assert isinstance(op, tc.OpRef)
        assert op.method == "GET"
        expected = tc.URI(a, "hello").path
        assert op.path == expected

    with tc.backend(kernel):
        assert a.hello() == "ok"
    assert len(kernel.dispatched) == 1
    method, path, _headers, _body = kernel.dispatched[0]
    assert (method, path) == ("GET", expected)


def test_stub_route_dispatch_forwards_bearer():
    kernel = _Kernel()

    class B(tc.Library):
        publisher = "example-devco"
        resource_name = "b"
        version = "0.1.0"

        @tc.get
        def hello(self):
            ...

    b = B()

    with tc.backend(kernel, token=_token("t")):
        assert b.hello() == "ok"

    expected = tc.URI(b, "hello").path
    assert len(kernel.dispatched) == 1
    method, path, headers, _body = kernel.dispatched[0]
    assert (method, path) == ("GET", expected)
    assert ("authorization", "Bearer t") in list(headers)


def test_stub_route_uses_annotated_return_type():
    class C(tc.Library):
        publisher = "example-devco"
        resource_name = "c"
        version = "0.1.0"

        @tc.get
        def hello(self) -> tc.String:
            ...

    c = C()
    with tc.backend(mode="deferred"):
        ref = c.hello()
    assert isinstance(ref, tc.String)
    assert isinstance(ref.op, tc.OpRef)


def test_stub_route_accepts_body_and_dispatches():
    kernel = _Kernel()

    class D(tc.Library):
        publisher = "example-devco"
        resource_name = "d"
        version = "0.1.0"

        @tc.get
        def hello(self) -> tc.String:
            ...

    d = D()
    cycle = []
    cycle.append(cycle)
    with tc.backend(mode="deferred"):
        with pytest.raises(TypeError, match="require keyword arguments"):
            d.hello("World")
        ref = d.hello(body="World")
        assert d.hello(body=cycle).op.body is cycle
    assert isinstance(ref, tc.String)
    assert ref.op.body == "World"

    with tc.backend(kernel):
        name = tc.String(tc.state.IdRef("name"))
        for arg in ({"name": name}, tc.Map({"name": name}), [name], tc.Tuple([name])):
            assert d.hello(body=arg).op.body is arg
        with pytest.raises(ValueError):
            d.hello(body=cycle)
        assert d.hello(body="World") == "ok"
    expected = tc.URI(d, "hello").path
    assert len(kernel.dispatched) == 1
    method, path, _headers, body = kernel.dispatched[0]
    assert (method, path) == ("GET", expected)
    assert body is not None


def test_backend_eager_mode_executes_stub_calls_by_default():
    kernel = _Kernel()

    class E(tc.Library):
        publisher = "example-devco"
        resource_name = "e"
        version = "0.1.0"

        @tc.get
        def hello(self) -> tc.String:
            ...

    e = E()
    with tc.backend(kernel, token=_token("token-auto")):
        assert e.hello() == "ok"

    expected = tc.URI(e, "hello").path
    assert len(kernel.dispatched) == 1
    method, path, headers, _body = kernel.dispatched[0]
    assert (method, path) == ("GET", expected)
    assert ("authorization", "Bearer token-auto") in list(headers)


def test_backend_mode_deferred_returns_plan():
    kernel = _Kernel()

    class F(tc.Library):
        publisher = "example-devco"
        resource_name = "f"
        version = "0.1.0"

        @tc.get
        def hello(self) -> tc.String:
            ...

    f = F()
    with tc.backend(kernel, mode="deferred"):
        deferred = f.hello()
        assert isinstance(deferred, tc.String)
        assert tc.execute(deferred) == "ok"

    expected = tc.URI(f, "hello").path
    assert len(kernel.dispatched) == 1
    method, path, _headers, _body = kernel.dispatched[0]
    assert (method, path) == ("GET", expected)


def test_backend_mode_can_be_switched_by_nested_backend_context():
    kernel = _Kernel()

    class G(tc.Library):
        publisher = "example-devco"
        resource_name = "g"
        version = "0.1.0"

        @tc.get
        def hello(self) -> tc.String:
            ...

    g = G()
    with tc.backend(kernel, token=_token("token-auto")):
        eager = g.hello()
        assert eager == "ok"

        with tc.backend(kernel, token=_token("token-auto"), mode="deferred"):
            deferred = g.hello()
            assert isinstance(deferred, tc.String)

        assert tc.execute(deferred) == "ok"
        eager_again = g.hello()
        assert eager_again == "ok"

    expected = tc.URI(g, "hello").path
    assert len(kernel.dispatched) == 3
    for method, path, headers, _body in kernel.dispatched:
        assert (method, path) == ("GET", expected)
        assert ("authorization", "Bearer token-auto") in list(headers)


def test_backend_mode_deferred_remains_deferred_when_nested():
    kernel = _Kernel()

    class H(tc.Library):
        publisher = "example-devco"
        resource_name = "h"
        version = "0.1.0"

        @tc.get
        def hello(self) -> tc.String:
            ...

    h = H()
    deferred = tc.backend(kernel, mode="deferred")
    with tc.backend(kernel) as eager:
        with deferred:
            plain = h.hello()
            assert isinstance(plain, tc.String)
            with pytest.raises(LookupError):
                with deferred:
                    nested = h.hello()
                    assert isinstance(nested, tc.String)
                    raise LookupError("leave the inner scope")
            assert try_current() is deferred
            assert tc.execute(plain) == "ok"
            assert tc.execute(nested) == "ok"
        assert try_current() is eager
    assert try_current() is None


def test_route_compilation_keeps_calls_symbolic_under_an_eager_backend():
    class Example(tc.Library):
        publisher = "example-devco"
        resource_name = "nested-call"
        version = "0.1.0"

        @tc.get
        def leaf(self) -> tc.Number:
            return 42

        @tc.get
        def outer(self):
            return self.leaf()

    kernel = _Kernel()
    with tc.backend(kernel):
        definition = compile_ir(Example)
        assert kernel.dispatched == []

    outer = definition[Example.class_id().path]["outer"]
    assert inspect_ir(outer) == ("GET", ("key",), [("result", ("GET", Example.class_id().child("leaf").path, None))])


def test_backend_mode_deferred_preserves_cross_library_dependency_paths(monkeypatch):
    kernel = _Kernel()
    remote = _Remote()
    monkeypatch.setattr(tc_host, "Host", lambda _origin: remote)

    class Local(tc.Library):
        publisher = "example-devco"
        resource_name = "local"
        version = "0.1.0"

        @tc.get
        def hello(self) -> tc.String:
            ...

    class Remote(tc.Library):
        publisher = "example-devco"
        resource_name = "remote"
        version = "0.1.0"
        authority = tc.URI.parse("https://api.example.test")

        @tc.get
        def ping(self, name: str) -> tc.String:
            ...

    local = Local()
    remote_lib = Remote()

    with tc.backend(
        kernel=kernel,
        token=_token("token-123"),
        mode="deferred",
    ):
        local_plan = local.hello()
        remote_plan = remote_lib.ping(name="World")
        assert isinstance(local_plan, tc.String)
        assert isinstance(remote_plan, tc.String)

        assert tc.execute(local_plan) == "ok"
        assert tc.execute(remote_plan) == {"remote": "ok"}

    local_path = tc.URI(local, "hello").path
    assert any(path == local_path for _, path, _, _ in kernel.dispatched)
    assert any(path.startswith("https://api.example.test/") for _, path, _, _ in remote.calls)


def test_backend_routes_authority_qualified_paths(monkeypatch):
    remote = _Remote()
    monkeypatch.setattr(tc_host, "Host", lambda _origin: remote)

    op = tc.opref.get("https://api.example.test/lib/example-devco/remote/0.1.0/ping")

    with tc.backend(token=_token("token-xyz")):
        assert tc.execute(op) == {"remote": "ok"}

    assert remote.calls == [
        (
            "GET",
            "https://api.example.test/lib/example-devco/remote/0.1.0/ping",
            None,
            [],
        )
    ]


def test_execute_path_only_without_backend_requires_explicit_kernel(monkeypatch):
    import tinychain._local as tc_local

    def unexpected_startup():
        pytest.fail("execution without a kernel attempted to open the embedded host")

    monkeypatch.setattr(tc_local, "kernel_handle", unexpected_startup)
    op = tc.opref.get("/lib/example-devco/local/0.1.0/ping")

    with pytest.raises(RuntimeError, match="no local kernel configured"):
        tc.execute(op)


def test_execute_requires_a_bound_operation():
    with pytest.raises(TypeError, match="expected OpRef or Ref"):
        tc.execute("ok")

    kernel = _Kernel()
    host = tc.Host("https://example.test")
    with tc.backend(kernel) as executor:
        for execute in (tc.execute, executor.execute, host.execute):
            for operation in (
                tc.state.GetOpRef("$self/items"),
                tc.opref.get("$self/items"),
                tc.state.GetOpRef("/items", tc.state.IdRef("missing")),
            ):
                with pytest.raises(ValueError, match="unbound"):
                    execute(operation)
    assert kernel.dispatched == []


def test_execute_without_backend_runs_authority_qualified_op(monkeypatch):
    remote = _Remote()
    monkeypatch.setattr(tc_host, "Host", lambda _origin: remote)
    op = tc.opref.post(
        "http://example.test/lib/example-devco/remote/0.1.0/ping",
        body={"name": "World"},
        headers=[("x-trace-id", "abc123")],
    )

    assert tc.execute(op) == {"remote": "ok"}
    assert remote.calls == [
        (
            "POST",
            "http://example.test/lib/example-devco/remote/0.1.0/ping",
            {"name": "World"},
            [("x-trace-id", "abc123")],
        )
    ]


def test_stub_route_emits_authority_qualified_path():
    class Remote(tc.Library):
        publisher = "example-devco"
        resource_name = "remote"
        version = "0.1.0"
        authority = tc.URI.parse("https://api.example.test:443")

        @tc.get
        def ping(self) -> tc.String:
            ...

    remote = Remote()
    with tc.backend(mode="deferred"):
        ref = remote.ping()
    assert isinstance(ref, tc.String)
    assert ref.op.path == "https://api.example.test:443/lib/example-devco/remote/0.1.0/ping"


def test_execute_without_backend_runs_authority_qualified_stub(monkeypatch):
    remote_target = _Remote()
    monkeypatch.setattr(tc_host, "Host", lambda _origin: remote_target)

    class Remote(tc.Library):
        publisher = "example-devco"
        resource_name = "remote"
        version = "0.1.0"
        authority = tc.URI.parse("https://api.example.test")

        @tc.get
        def ping(self, name: str) -> tc.String:
            ...

    remote = Remote()
    assert remote.ping(name="World") == {"remote": "ok"}
    assert remote_target.calls == [
        (
            "GET",
            "https://api.example.test/lib/example-devco/remote/0.1.0/ping",
            "World",
            [],
        )
    ]


def test_backend_authority_op_header_overrides_forwarded_bearer_token(monkeypatch):
    remote = _Remote()
    monkeypatch.setattr(tc_host, "Host", lambda _origin: remote)
    op = tc.opref.post(
        "https://api.example.test/lib/example-devco/remote/0.1.0/ping",
        body={"name": "World"},
        headers=[("authorization", "Bearer op-token")],
    )

    with tc.backend(token=_token("token-xyz")):
        assert tc.execute(op) == {"remote": "ok"}

    assert remote.calls == [
        (
            "POST",
            "https://api.example.test/lib/example-devco/remote/0.1.0/ping",
            {"name": "World"},
            [("authorization", "Bearer op-token")],
        )
    ]
