"""Inspect lexical scopes in Python authoring forms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from tinychain_local import _MAX_SCALAR_DEPTH, _MAX_VALUE_DEPTH

from .state import Collection, OpDef, State, TCRef, form_of
from .state.scalar.refs import After, Cond, ForEach, IdRef, OpRef, While, _validate_id


def _leaves(node, remaining=_MAX_SCALAR_DEPTH):
    """Unwrap ordinary State containers, leaving scopes and collections intact."""
    if isinstance(node, State):
        # Forwarding a wrapper consumes no structural depth, as in native lowering.
        for _ in range(_MAX_VALUE_DEPTH):
            if isinstance(node, (TCRef, Collection)):
                yield node
                return
            node = form_of(node)
            if not isinstance(node, State):
                break
        else:
            raise ValueError("cyclic or excessively nested State wrapper")

    if isinstance(node, Mapping):
        children = node.values()
    elif isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray, memoryview, range)):
        children = node
    else:
        if isinstance(node, OpDef):
            yield node
        return

    if not remaining:
        raise ValueError("State exceeds its structural depth limit")
    for child in children:
        yield from _leaves(child, remaining - 1)


def is_symbolic(value: object) -> bool:
    """A route may accept a literal OpDef or collection without inspecting its contents."""
    return any(isinstance(form_of(leaf), TCRef) for leaf in _leaves(value))


def _walk(node, bind, use) -> None:
    def scope(names, visible, owner):
        bind(names, visible, owner)
        return visible.union(names)

    def visit(node, visible):
        for leaf in _leaves(node):
            inspect(leaf, visible)

    def inspect(node, visible):
        if isinstance(node, OpDef):
            names = (*node._parameters(), *(name for name, _ in node.form))
            local = scope(names, visible, "OpDef")
            for _, value in node.form:
                visit(value, local)
        elif isinstance(node, IdRef):
            use(node.name, visible, False)
        elif isinstance(node, OpRef):
            if node.subject.startswith("$"):
                name, slash, _ = node.subject[1:].partition("/")
                use(name, visible, bool(slash))
            visit(node._argument_form(), visible)
        elif isinstance(node, After):
            visit(node.when, visible)
            visit(node.then, visible)
        elif isinstance(node, Cond):
            visit(node.cond, visible)
            visit(node.then, visible)
            visit(node.or_else, visible)
        elif isinstance(node, While):
            visit(node.state, visible)
            callback = scope(("state",), visible, "While callback")
            visit(node.cond, callback)
            visit(node.op, callback)
        elif isinstance(node, ForEach):
            visit(node.items, visible)
            visit(node.op, scope((node.item_name,), visible, "ForEach"))
        elif isinstance(node, Collection):
            form = form_of(node)
            if form is not node:
                visit(form, visible)

    visit(node, frozenset())


def requires(
    node: object,
    required: set[str],
    *,
    routed: set[str] | None = None,
) -> None:
    """Collect free inputs and optionally those used as routed subjects."""

    def use(name, visible, is_routed):
        if name and name != "self" and name not in visible:
            required.add(name)
            if routed is not None and is_routed:
                routed.add(name)

    _walk(node, lambda *_: None, use)


def bindings(node: object, names: set[str]) -> None:
    """Collect binders nested in the form for compiler-generated name safety."""
    _walk(node, lambda local, *_: names.update(local), lambda *_: None)


def validate(opdef: object) -> None:
    """Validate an OpDef as an immutable, single-assignment lexical graph."""

    def bind(names, visible, owner):
        local: set[str] = set()
        for name in names:
            _validate_id(name)
            if name == "self":
                raise ValueError("$self is reserved and cannot be bound")
            if name in local:
                raise ValueError(f"duplicate {owner} binding {name!r}")
            if name in visible:
                raise ValueError(f"{owner} binding {name!r} shadows an enclosing binding")
            local.add(name)

    _walk(opdef, bind, lambda name, *_: _validate_id(name))
