from __future__ import annotations

import os

import pytest

import tinychain as tc
import tinychain.testing as tc_testing


def inspect_ir(value: object) -> object:
    """Compare typed authoring trees by their semantic fields."""
    if isinstance(value, tc.state.OpRef):
        return (value.method, value.subject, inspect_ir(value._argument_form()))
    if isinstance(value, tc.state.IdRef):
        return ("ID", value.name)
    if isinstance(value, tc.state.OpDef):
        return (value.method, value._parameters(), [(name, inspect_ir(item)) for name, item in value.form])
    if isinstance(value, tc.state.After):
        return ("After", inspect_ir(value.when), inspect_ir(value.then))
    if isinstance(value, tc.state.Cond):
        return ("Cond", inspect_ir(value.cond), inspect_ir(value.then), inspect_ir(value.or_else))
    if isinstance(value, tc.state.While):
        return ("While", inspect_ir(value.cond), inspect_ir(value.op), inspect_ir(value.state))
    if isinstance(value, tc.state.ForEach):
        return ("ForEach", inspect_ir(value.items), inspect_ir(value.op), value.item_name)
    if isinstance(value, tc.state.State):
        return inspect_ir(tc.state.form_of(value))
    if isinstance(value, dict):
        return {key: inspect_ir(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [inspect_ir(item) for item in value]
    return value


def require_cargo() -> None:
    if not tc_testing.cargo_available():
        pytest.fail("`cargo` not found; install Rust tooling to run these tests")


def require_tinychain_local():
    import tinychain._local as tc_local

    try:
        handle = tc_local.kernel_handle()
        _ = handle.local
    except (AttributeError, RuntimeError, TypeError) as err:
        pytest.fail(f"tinychain-local kernel runtime is unavailable: {err}")

    return tc_local, handle


def require_local_tensor_backend() -> tuple[object, object]:
    require_tinychain_local()
    return (
        lambda shape, values: tc.Tensor.dense("u64", shape, values),
        lambda shape, values: tc.Tensor.dense("f64", shape, values),
    )


def install_token(*lib_paths: str) -> tc.auth.SignedBearerToken:
    host = os.environ.get("TC_TOKEN_HOST", "http://127.0.0.1:8702")
    actor_id = os.environ.get("TC_ACTOR_ID", "example-admin")
    return tc.auth.mint_rjwt_token(host=host, actor_id=actor_id, libs=lib_paths)
