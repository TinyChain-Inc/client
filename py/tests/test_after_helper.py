from __future__ import annotations

import tinychain as tc

from .support import inspect_ir


def test_after_preserves_wrapped_type() -> None:
    with tc.scoped_context() as cxt:
        dep = tc.state.id("left").eq(1)
        value = tc.String(tc.state.IdRef("right")).render(x=1)

        result = tc.state.after(dep, value)

        assert isinstance(result, tc.state.Scalar)
        assert inspect_ir(result) == ("After", inspect_ir(dep), ("POST", "$right/render", {"x": 1}))
        assert list(cxt.form()) == []


def test_state_after_returns_scalar_and_binds_dependency() -> None:
    with tc.scoped_context() as cxt:
        dep = tc.state.id("a").eq(0)
        then = tc.state.id("b")

        result = tc.state.after(dep, then)

        assert isinstance(result, tc.state.Scalar)
        assert inspect_ir(result) == ("After", inspect_ir(dep), inspect_ir(then))
        reference = tc.state.form_of(result)
        assert tc.state.After(dep, then) in {reference}
        assert list(cxt.form()) == []
