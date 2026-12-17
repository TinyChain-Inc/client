from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

from ..._lexical import requires

if TYPE_CHECKING:
    from . import OpDef, Scalar


def infer_reduce_item_name(
    op: "OpDef | Scalar | object",
    value: "Scalar | object",
) -> str:
    resolved_op = _resolve_reduce_opdef(op)
    if resolved_op is None:
        raise TypeError("reduce requires a concrete OpDef to infer item binding")

    state_keys = _reduce_state_keys(value)
    referenced_ids: set[str] = set()
    subject_ids: set[str] = set()
    requires(resolved_op, referenced_ids, routed=subject_ids)

    subject_candidates = sorted(subject_ids - state_keys)
    if len(subject_candidates) == 1:
        return subject_candidates[0]
    if len(subject_candidates) > 1:
        raise TypeError(
            "reduce item binding is ambiguous; reducer references multiple subject inputs: "
            + ", ".join(subject_candidates)
        )

    # A reducer which ignores its item still needs a collision-free callback
    # binder. Captures remain ordinary unresolved requirements and are never
    # reverse-resolved through an ambient authoring Context.
    used = referenced_ids | state_keys | {name for name, _ in resolved_op.form}
    index = 0
    while f"_item{index}" in used:
        index += 1
    return f"_item{index}"


def _reduce_state_keys(value: "Scalar | object") -> set[str]:
    from ..base import form_of

    value = form_of(value)
    if isinstance(value, Mapping):
        keys: set[str] = set()
        for key in value.keys():
            if not isinstance(key, str):
                raise TypeError("reduce state map keys must be strings")
            keys.add(key)
        return keys

    return set()


def _resolve_reduce_opdef(op: "OpDef | Scalar | object") -> "OpDef | None":
    from . import OpDef, Scalar, form_of

    if isinstance(op, OpDef):
        return op

    if not isinstance(op, Scalar):
        return None

    node: object = op
    seen: set[int] = set()
    while isinstance(node, Scalar) and id(node) not in seen:
        seen.add(id(node))
        node = form_of(node)
        if isinstance(node, OpDef):
            return node

    return None
