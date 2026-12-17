from __future__ import annotations

from types import SimpleNamespace

import pytest

import tinychain as tc
import tinychain._local as tc_local
from tinychain.library import compile_ir

from .support import inspect_ir

_TOKEN = SimpleNamespace(
    host="/host",
    actor_id="test",
    alg="falcon512",
    public_key_b64="test",
    bearer_token="test-token",
)


def _use_kernel_handle(monkeypatch, handle: type) -> None:
    monkeypatch.setattr(tc_local, "kernel_handle", lambda: handle)


def test_with_library_passes_only_the_canonical_literal(tmp_path, monkeypatch):
    class FakeKernelHandle:
        calls: list[tuple[object | None, str | None, str | None]] = []
        sent: dict | None = None

        @classmethod
        def local(cls, *, token=None, data_dir=None, workspace=None):
            cls.calls.append((token, data_dir, workspace))
            return cls()

        def request(self, method, path, *, headers=None, body=None):
            type(self).sent = body

    _use_kernel_handle(monkeypatch, FakeKernelHandle)

    class A(tc.Library):
        publisher = "example-devco"
        resource_name = "a"
        version = "0.1.0"

        @tc.get
        def answer(self) -> tc.Number:
            return 42

    assert isinstance(tc.kernel.with_library(A(), data_dir=tmp_path, token=_TOKEN), FakeKernelHandle)
    token, data_dir, workspace = FakeKernelHandle.calls.pop()
    literal = compile_ir(A())
    assert inspect_ir(FakeKernelHandle.sent) == inspect_ir(literal)
    assert token is _TOKEN
    assert data_dir == str(tmp_path)
    assert workspace == str(tmp_path.with_name(f"{tmp_path.name}-workspace"))


def test_with_library_compiles_authority_into_dependency_reference(tmp_path, monkeypatch):
    class FakeKernelHandle:
        definition: dict | None = None

        @classmethod
        def local(cls, **_kwargs):
            return cls()

        def request(self, method, path, *, headers=None, body=None):
            type(self).definition = body

    _use_kernel_handle(monkeypatch, FakeKernelHandle)

    class Remote(tc.Library):
        publisher = "example-devco"
        resource_name = "remote"
        version = "0.1.0"

        @tc.get
        def ping(self, name: str) -> tc.String:
            ...

    class Local(tc.Library):
        publisher = "example-devco"
        resource_name = "local"
        version = "0.1.0"

        remote = Remote(authority=tc.URI.parse("https://api.example.test"))

        @tc.get
        def ping(self, name: str) -> tc.String:
            return self.remote.ping(name=name)

    tc.kernel.with_library(Local(), data_dir=tmp_path, token=_TOKEN)
    route = FakeKernelHandle.definition[Local.class_id().path]["ping"]
    assert inspect_ir(route.form[-1][1])[:2] == ("GET", "https://api.example.test/lib/example-devco/remote/0.1.0/ping")


def test_with_library_installs_classes_before_linking_the_library(tmp_path, monkeypatch):
    class FakeKernelHandle:
        requests: list[tuple] = []

        @classmethod
        def local(cls, **_kwargs):
            return cls()

        def request(self, method, path, *, headers=None, body=None):
            type(self).requests.append((path, body))

    _use_kernel_handle(monkeypatch, FakeKernelHandle)

    class Point(tc.Class, tc.Map):
        publisher = "example-devco"
        resource_name = "point"
        version = "1.0.0"

    class Geometry(tc.Library):
        publisher = "example-devco"
        resource_name = "geometry"
        version = "1.0.0"
        classes = (Point,)

    tc.kernel.with_library(Geometry(), data_dir=tmp_path, token=_TOKEN)

    assert [path for path, _ in FakeKernelHandle.requests] == ["/class", "/lib"]
    library_put = FakeKernelHandle.requests[-1][1]
    assert inspect_ir(library_put[Geometry.class_id().path]["point"]) == Point.class_id().path


def test_with_library_rejects_dependency_override_argument(tmp_path):
    class A(tc.Library):
        publisher = "example-devco"
        resource_name = "a"
        version = "0.1.0"

    with pytest.raises(TypeError, match="dependency"):
        tc.kernel.with_library(
            A(), data_dir=tmp_path, token=_TOKEN, dependency=tc.URI("lib")
        )


def test_for_library_alias_is_removed():
    assert not hasattr(tc.kernel, "for_library")
