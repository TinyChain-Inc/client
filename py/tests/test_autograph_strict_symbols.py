from __future__ import annotations

import pytest

import tinychain as tc
from tinychain._autograph import AutographAssignmentError, AutographControlFlowError, transform
from tinychain.library import compile_ir


def test_autograph_rejects_non_tinychain_global_call() -> None:
    class A(tc.Library):
        publisher = "example-devco"
        resource_name = "a"
        version = "0.1.0"

        @tc.post
        def route(self, x: tc.Number):
            return urllib.request.urlopen("https://example.com")

    with pytest.raises(Exception, match="unsupported name urllib in autograph expression"):
        compile_ir(A)


def test_autograph_rejects_tensorflow_style_global_symbol() -> None:
    tf = object()

    class A(tc.Library):
        publisher = "example-devco"
        resource_name = "a"
        version = "0.1.0"

        @tc.post
        def route(self, x: tc.Number):
            return tf.add(x, x)

    with pytest.raises(Exception, match="unsupported name tf in autograph expression"):
        compile_ir(A)


def test_autograph_rejects_jax_style_global_symbol() -> None:
    jax = object()

    class A(tc.Library):
        publisher = "example-devco"
        resource_name = "a"
        version = "0.1.0"

        @tc.post
        def route(self, x: tc.Number):
            return jax.numpy.sin(x)

    with pytest.raises(Exception, match="unsupported name jax in autograph expression"):
        compile_ir(A)


def test_autograph_allows_tinychain_expression_graphs() -> None:
    class A(tc.Library):
        publisher = "example-devco"
        resource_name = "a"
        version = "0.1.0"

        @tc.post
        def route(self, x: tc.Number):
            y = x + 1
            return tc.state.cond(x.eq(1), y, x)

    ir = compile_ir(A)
    route = ir[A.class_id().path]["route"]
    assert isinstance(route, tc.state.PostOpDef)


@pytest.mark.parametrize("expr", ["x and x", "not x", "0 < x < 2", "x is None", "x in [1]"])
def test_autograph_rejects_implicit_truth_tests(expr):
    def route(self, x):
        return x

    with pytest.raises(AutographControlFlowError):
        transform(route, source=f"def route(self, x):\n    return [{expr}]\n")


@pytest.mark.parametrize("target", ["rows, *cols", "rows, (cols,)"])
def test_autograph_rejects_unsupported_unpacking_targets(target):
    def route(self, x):
        return x

    with pytest.raises(AutographAssignmentError):
        transform(route, source=f"def route(self, x):\n    {target} = x.shape\n")


@pytest.mark.parametrize("body", [
    "x[0] += 1",
    "x[0] = x[1] = 1",
    "if x:\n        x[0] = 1",
])
def test_autograph_rejects_unsupported_tensor_stores(body):
    from tinychain._autograph import AutographControlFlowError

    def route(self, x):
        return x

    with pytest.raises((AutographAssignmentError, AutographControlFlowError)):
        transform(route, source=f"def route(self, x):\n    {body}\n")


def test_autograph_indexed_store_requires_tensor():
    def route(self, x):
        x[0] = 1

    compiled = transform(route)
    with tc.scoped_context(), pytest.raises(AutographAssignmentError):
        compiled(None, tc.state.id("table"))


def test_autograph_rejects_tensor_iteration():
    def route(self, tensor):
        for element in tensor:
            incremented = element + 1

    with tc.scoped_context(), pytest.raises(TypeError):
        transform(route)(None, tc.state.scalar_for_hint("tensor", tc.Tensor))
