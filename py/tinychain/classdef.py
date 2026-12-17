from __future__ import annotations

import inspect

from .state import Scalar, State, TCRef, autobox, form_of, id as state_id
from .uri import URI, uri, validate_publisher, validate_resource_path, validate_version


_CLASS_ROOT_URI = URI("class")
_METADATA = frozenset({"publisher", "resource_name", "version", "dependencies"})


def _is_data_member(value: object) -> bool:
    return not inspect.isroutine(value) and not hasattr(type(value), "__get__")


class ClassError(ValueError):
    """An actionable Class authoring error."""


class InvalidClassParent(ClassError):
    pass


class MissingClassMember(ClassError, AttributeError):
    pass


class UnsupportedClassOverride(ClassError):
    pass


def _native_parent_id(parent: type[State]) -> URI:
    parent_uri = getattr(parent, "__uri__", None)
    if not isinstance(parent_uri, URI) or not str(parent_uri).startswith(f"{uri(State)}/"):
        raise InvalidClassParent(
            "Class parent must be a user-defined Class or a native State type"
        )
    return parent_uri


class Class(State):
    """A canonical user-defined TinyChain Class.

    Define subclasses with class-level ``publisher``, ``resource_name``, and
    ``version`` metadata and an explicit native base, for example
    ``class User(tc.Class, tc.Map)``. Python subclassing a user-defined
    Class declares Class inheritance rather than granting dependency authority.
    Calling the subclass constructs a symbolic instance.
    """

    __uri__ = _CLASS_ROOT_URI
    publisher: str
    resource_name: str
    version: str

    # A Class with a native Value parent lowers its instance expression here.
    _lower = State._lower

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        parent = cls._parent_class()
        cls._validate_identity()
        if issubclass(parent, Class):
            cls._validate_overrides(parent)
        else:
            _native_parent_id(parent)

    @classmethod
    def _parent_class(cls) -> type[State]:
        parents = [
            base
            for base in cls.__bases__
            if isinstance(base, type) and issubclass(base, State) and base is not Class
        ]
        if len(parents) != 1:
            raise InvalidClassParent("Class must have exactly one declared parent")
        return parents[0]

    @classmethod
    def _validate_identity(cls) -> tuple[str, str, str]:
        publisher = getattr(cls, "publisher", None)
        resource_name = getattr(cls, "resource_name", None)
        version = getattr(cls, "version", None)
        if not publisher or not resource_name or not version:
            raise TypeError("Class requires class publisher, resource_name, and version")
        return (
            validate_publisher(publisher),
            "/".join(validate_resource_path(resource_name)),
            validate_version(version),
        )

    @classmethod
    def class_id(cls) -> URI:
        publisher, resource_name, version = cls._validate_identity()
        return URI(_CLASS_ROOT_URI, publisher, *resource_name.split("/"), version)

    @classmethod
    def parent_id(cls) -> URI:
        parent = cls._parent_class()
        if issubclass(parent, Class):
            return parent.class_id()
        return _native_parent_id(parent)

    @classmethod
    def _declarations(cls, include_inherited: bool) -> dict[str, tuple[type[Class], object]]:
        from .library import Route

        if include_inherited and issubclass(parent := cls._parent_class(), Class):
            declarations = parent._declarations(True)
        else:
            declarations = {}
        declarations.update(
            (name, (cls, value))
            for name, value in vars(cls).items()
            if not name.startswith("_") and name not in _METADATA
            and (isinstance(value, Route) or _is_data_member(value))
        )
        return declarations

    @classmethod
    def _validate_overrides(cls, parent: type[Class]) -> None:
        from .library import Route

        inherited = parent._declarations(True)
        for name, (_, value) in cls._declarations(False).items():
            if name not in inherited:
                continue
            old_is_method = isinstance(inherited[name][1], Route)
            new_is_method = isinstance(value, Route)
            if old_is_method != new_is_method:
                raise UnsupportedClassOverride(
                    f"Class member {name!r} cannot change between data and method"
                )

    @classmethod
    def prototype(cls, *, include_inherited: bool = False) -> dict[str, object]:
        from .library import Route

        return {
            name: value.opdef(owner._self_placeholder()) if isinstance(value, Route) else autobox(value)
            for name, (owner, value) in cls._declarations(include_inherited).items()
        }

    @classmethod
    def definition(cls) -> dict[str, object]:
        """Return the typed Class definition submitted during installation."""
        from .state.value import Link

        return {str(cls.class_id()): {
            "parent": Link(cls.parent_id()),
            "prototype": cls.prototype(),
        }}

    @classmethod
    def _self_placeholder(cls) -> "Class":
        instance = object.__new__(cls)
        State.__init__(instance, form_of(state_id("self")))
        return instance

    def __init__(self, parent: object = None, /, **members: object) -> None:
        if isinstance(parent, TCRef) and not members:
            State.__init__(self, parent)
            return
        if parent is not None and members:
            raise TypeError("Class construction accepts a native parent or member keywords, not both")
        if parent is not None:
            State.__init__(self, form_of(Scalar._get_ref(type(self).class_id(), parent)))
        else:
            State.__init__(self, form_of(Scalar._post_ref(type(self).class_id(), members)))

    def id(self) -> URI:
        return type(self).class_id()

    def __getattribute__(self, name: str) -> object:
        if not name.startswith("_") and name not in _METADATA:
            for base in type(self).__mro__:
                if base is Class:
                    break
                if name in vars(base):
                    value = vars(base)[name]
                    if _is_data_member(value):
                        return self._get(name, rtype=autobox(value)._operation_result_type())
                    break
        return super().__getattribute__(name)

    def _route_subject(self, name):
        return self._subject_path(name)

    def __getattr__(self, name: str) -> object:
        raise MissingClassMember(f"{type(self).__name__} has no Class member {name!r}")
