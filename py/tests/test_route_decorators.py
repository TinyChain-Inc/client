from __future__ import annotations

import tinychain as tc

from .support import inspect_ir


def test_route_decorators_return_typed_refs():
    class A(tc.Library):
        publisher = "example-devco"
        resource_name = "a"
        version = "0.1.0"

        @tc.get
        def hello(self) -> tc.String:
            ...

    a = A()
    with tc.backend(mode="deferred"):
        ref = a.hello()
    assert isinstance(ref, tc.String)
    assert ref.op.method == "GET"


def test_standalone_decorator_lowers_runtime_ref_to_canonical_ir():
    @tc.get
    def auth_context() -> tc.Ref:
        return tc.auth.context()

    assert inspect_ir(auth_context) == ('GET', ('key',), [('result', ('GET', '/host/auth/context', None))])
