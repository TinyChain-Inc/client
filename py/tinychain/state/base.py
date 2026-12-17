from __future__ import annotations

from typing import get_origin

from ..uri import URI


class State:
    __slots__ = ("_form",)
    __uri__: URI = URI("state")

    def __init__(self, form: object = None):
        self._form = form

    def __setattr__(self, name: str, value: object) -> None:
        if name == "_ctx":
            raise AttributeError("State bindings belong to Context, not State instances")
        object.__setattr__(self, name, value)

    def __bool__(self) -> bool:
        from .scalar import _as_opref

        if _as_opref(self._form) is not None:
            raise TypeError("a symbolic State has no Python truth value; use tc.state.cond")
        return bool(self._form)

    def __hash__(self) -> int:
        from ._ops import _freeze_shape

        return hash(_freeze_shape(self._form))

    @classmethod
    def _from_form(cls, form: object):
        state = object.__new__(cls)
        State.__init__(state, form)
        return state

    def _lower(self, scope):
        return self._form

    def _with_form(self, form: object) -> State:
        """Refer to the same value through a different form."""
        return _from_hint(getattr(self, "__orig_class__", type(self)), form)

    def _operation_result_type(self):
        return getattr(self, "__orig_class__", type(self))

    @classmethod
    def _inherits_native_kind(cls) -> bool:
        return any(
            issubclass(base, State) and base.__uri__ == cls.__uri__
            for base in cls.__bases__
        )

    @classmethod
    def _get_ref(cls, subject: str, key: object = None, *, rtype=None):
        from .scalar.refs import GetOpRef

        return _from_hint(rtype or cls, GetOpRef(subject, key))

    @classmethod
    def _put_ref(cls, subject: str, key: object, value: object):
        from .scalar.refs import PutOpRef

        return cls._from_form(PutOpRef(subject, key, value))

    @classmethod
    def _post_ref(cls, subject: str, params: object | None = None, *, rtype=None):
        from .scalar.refs import PostOpRef

        return _from_hint(rtype or cls, PostOpRef(subject, {} if params is None else params))

    @classmethod
    def _delete_ref(cls, subject: str, key: object = None):
        from .scalar.refs import DeleteOpRef

        return cls._from_form(DeleteOpRef(subject, key))

    def _direct_subject(self) -> str | None:
        from .scalar.refs import IdRef, TCRef
        from .value import Link

        if isinstance(self._form, Link) and isinstance(path := form_of(self._form), str):
            return path
        if isinstance(self._form, TCRef) and isinstance(ref := form_of(self._form), IdRef):
            return ref.key()
        return None

    def _subject_path(self, method: str | None) -> str:
        from ._ops import _value_subject

        subject = _value_subject(self)
        return f"{subject}/{method}" if method else subject

    def _get(self, method: str | None = None, key: object = None, *, rtype: type | None = None):
        return self._get_ref(self._subject_path(method), key, rtype=rtype or self._operation_result_type())

    def _put(self, value: object, method: str | None = None, key: object = None, *, rtype: type | None = None):
        cls = rtype or self._operation_result_type()
        return cls._put_ref(self._subject_path(method), key, value)

    def _post(self, method: str | None = None, params: object | None = None, *, rtype: type | None = None):
        return self._post_ref(self._subject_path(method), params, rtype=rtype or self._operation_result_type())

    def _delete(self, method: str | None = None, key: object = None, *, rtype: type | None = None):
        cls = rtype or self._operation_result_type()
        return cls._delete_ref(self._subject_path(method), key)


def _from_hint(hint, form: object) -> State:
    """Preserve a parameterized container when binding a native or symbolic form."""
    origin = get_origin(hint)
    if origin is None:
        return hint._from_form(form)
    value = origin._from_form(form)
    value.__orig_class__ = hint
    return value


def form_of(value: object) -> object:
    """Return the immediate form of a State, leaving ordinary Python objects unchanged."""
    return value._form if isinstance(value, State) else value


def _common_type(*types: type, default: type = State) -> type:
    if types:
        if all(hint == types[0] for hint in types[1:]):
            return types[0]
        types = tuple(get_origin(hint) or hint for hint in types)
        for base in types[0].__mro__:
            if issubclass(types[0], State) and not issubclass(base, State):
                continue
            if base is not object and all(base in cls.__mro__ for cls in types[1:]):
                return base
    return default
