"""Authoring hooks for the native Python boundary."""

from tinychain_local import _link_text, _render_string, _tensor_dtype_path, _tensor_input, _value_binary


def _lower_leaf(value: object, scope) -> object:
    from .opref import OpRef
    from .state.base import State
    from .state.scalar import OpDef
    from .uri import URI

    if isinstance(value, (State, OpDef)):
        return value._lower(scope)
    if isinstance(value, URI):
        return scope.link(str(value))
    if isinstance(value, OpRef):
        raise TypeError("runtime requests must be lowered by the Library compiler")
    raise TypeError(f"cannot lower form {type(value).__name__}")
