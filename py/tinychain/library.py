from __future__ import annotations

import inspect
import pathlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, get_args, get_origin, get_type_hints

from . import _autograph, _lexical
from .auth import bearer_token as _bearer_token
from .context import ContextResult, _active_context, _scoped_context
from .opref import OpRef
from .ref import Ref
from .state import (
    Collection,
    DeleteOpDef,
    DeleteOpRef,
    GetOpDef,
    GetOpRef,
    Map,
    OpDef,
    PostOpDef,
    PostOpRef,
    PutOpDef,
    PutOpRef,
    Scalar,
    State,
    Tuple,
    autobox,
    scalar_for_hint,
)
from .state.base import _common_type, _from_hint
from .state.value import Bool, Number, String, Value
from .uri import (
    URI,
    _segment,
    validate_publisher,
    validate_resource_path,
    validate_version,
)


_INJECTED_ROUTE_PARAM_NAMES = {"cxt", "ctx", "txn"}
_LIB_ROOT_URI = URI("lib")


def _is_method(form: Callable[..., Any]) -> bool:
    names = list(getattr(form, "__code__", None).co_varnames or ())
    return bool(names and names[0] == "self")


def _runtime_type_hint(hint: object) -> type:
    if hint is str:
        return String
    if hint is bool:
        return Bool
    if hint in (int, float):
        return Number

    origin = get_origin(hint)
    if origin in (Map, Tuple):
        return hint
    if hint is dict or origin is dict:
        return Map
    if hint in (list, tuple) or origin in (list, tuple):
        return Tuple
    if origin is not None:
        args = [_runtime_type_hint(arg) for arg in get_args(hint) if arg is not type(None)]
        return _common_type(*args, default=Value)
    if isinstance(hint, type) and issubclass(hint, (Collection, Ref, Scalar)):
        return hint
    return Value


def _signature(form: Callable[..., Any]) -> inspect.Signature:
    sig = inspect.signature(form)
    try:
        hints = get_type_hints(form, globalns=form.__globals__)
    except (NameError, TypeError):
        hints = {}

    params = [
        param.replace(annotation=_runtime_type_hint(hints.get(param.name, param.annotation)))
        for param in sig.parameters.values()
    ]
    result = _runtime_type_hint(hints["return"]) if "return" in hints else inspect.Signature.empty
    return sig.replace(parameters=params, return_annotation=result)


def self_subject(*path: str) -> str:
    if not path:
        return "$self"
    return "$self/" + "/".join(path)


def _route_body_from_call(method: str, signature: inspect.Signature, args, kwargs) -> object:
    body = None
    if args:
        raise TypeError("TinyChain route stubs require keyword arguments or one explicit body=")

    if kwargs:
        if len(kwargs) == 1 and "body" in kwargs:
            body = kwargs["body"]
        elif method == "POST":
            body = kwargs
        else:
            param_names = [name for name in signature.parameters if name not in _INJECTED_ROUTE_PARAM_NAMES]
            if len(param_names) != 1 or set(kwargs) != set(param_names):
                raise TypeError(
                    f"TinyChain {method} stubs require the keyword argument "
                    f"`{param_names[0]}` or `body`"
                    if len(param_names) == 1
                    else f"TinyChain {method} stubs require one explicit `body`"
                )
            body = kwargs[param_names[0]]

    return body


def _execute_route_result_if_needed(result: object, body: object) -> object:
    from .executor import try_current

    exec_ctx = try_current()
    if exec_ctx is not None and not exec_ctx.is_eager():
        return result

    if _lexical.is_symbolic(result) or _lexical.is_symbolic(body):
        return result

    import tinychain as tc

    return tc.execute(result)


def _append_provider(
    form: list[tuple[str, Scalar]],
    preferred: str,
    value: object,
    reserved: set[str],
) -> None:
    boxed = autobox(value)
    used = reserved | {name for name, _ in form}
    for _, existing in form:
        _lexical.bindings(existing, used)
    _lexical.bindings(boxed, used)
    name = preferred
    index = 0
    while name in used:
        name = f"_{preferred}{index}"
        index += 1
    form.append((name, boxed))


def _operation(method: str, subject: str, body: object):
    if method == "GET":
        return GetOpRef(subject, body)
    if method == "PUT":
        if not isinstance(body, (list, tuple)) or len(body) != 2:
            raise TypeError("TinyChain PUT requires [key, value]")
        return PutOpRef(subject, *body)
    if method == "POST":
        if body is not None and not isinstance(body, Mapping):
            raise TypeError("TinyChain POST requires a mapping")
        return PostOpRef(subject, {} if body is None else body)
    if method == "DELETE":
        return DeleteOpRef(subject, body)
    raise ValueError(f"unsupported route method {method}")


def _lower_request(request: OpRef):
    if request.headers:
        raise TypeError("runtime request headers cannot be encoded in TinyChain IR")
    return _operation(request.method, request.path, request.body)


def _library_class(library: "Library | type[Library]") -> type["Library"]:
    if isinstance(library, type) and issubclass(library, Library):
        return library
    if isinstance(library, Library):
        return type(library)
    raise TypeError("expected a Library class")


def _class_identity(cls: type["Library"]) -> tuple[str, str, str]:
    """Return the validated canonical ``(publisher, resource_name, version)``.

    ``resource_name`` is the single source of truth for the library name path
    component ``/lib/{publisher}/{resource_name}/{version}``. It is class-level
    metadata with the same inheritance semantics as ``publisher`` and
    ``version``; there is no derivation from the Python class name.
    """
    # A raw ``name`` field is never a source of Library identity, regardless of
    # its value or type, and even when a valid ``resource_name`` is also
    # declared. Walk the MRO (nearest declaration wins, mirroring attribute
    # resolution) so inherited raw declarations cannot bypass validation. A
    # decorated route method named ``name`` is a ``Route`` descriptor, not a raw
    # identity field, and remains valid.
    for klass in cls.__mro__:
        if klass is Library:
            break
        if "name" in klass.__dict__:
            if not isinstance(klass.__dict__["name"], Route):
                raise TypeError(
                    "Library identity comes from resource_name; a raw class-level "
                    "'name' field is not supported"
                )
            break
    publisher = getattr(cls, "publisher", None)
    resource_name = getattr(cls, "resource_name", None)
    version = getattr(cls, "version", None)
    if not publisher or not resource_name or not version:
        raise TypeError("Library requires class publisher, resource_name, and version")
    return (
        validate_publisher(publisher),
        "/".join(validate_resource_path(resource_name)),
        validate_version(version),
    )


def _validate_library_class(library: type["Library"]) -> None:
    if "__init__" in library.__dict__:
        raise TypeError("Library subclasses must not define __init__")
    _class_identity(library)


@dataclass(frozen=True, slots=True)
class Route:
    method: str
    form: Callable[..., Any]
    source: Optional[str] = None
    name: Optional[str] = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not callable(self.form):
            raise TypeError(f"expected a callable, got {type(self.form).__name__}")
        if not _is_method(self.form):
            raise TypeError(
                "TinyChain route decorators are only valid on instance methods (first arg must be `self`)"
            )

    def __set_name__(self, _owner: type, attr_name: str) -> None:
        if self.name is None:
            object.__setattr__(self, "name", attr_name)

    def _bound_signature(self) -> inspect.Signature:
        sig = _signature(self.form)
        params = list(sig.parameters.values())
        if not params or params[0].name != "self":
            raise TypeError("route form must begin with a `self` parameter")
        return sig.replace(parameters=params[1:])

    def opdef(self, instance: object) -> OpDef:
        from .classdef import Class

        if isinstance(instance, Class):
            return _compile_opdef_route(self, instance)
        library_cls = _library_class(instance)
        _validate_library_class(library_cls)
        # Identity is class-authoritative: route compilation always uses a fresh
        # class-derived instance, so instance-level mutation cannot affect it.
        subject = library_cls._compile_subject(None)
        return _compile_opdef_route(self, subject)

    def __get__(self, instance: object, owner: type | None = None):
        if instance is None:
            return self

        name = self.name or self.form.__name__
        signature = self._bound_signature()
        rtype = signature.return_annotation
        if rtype in (inspect.Signature.empty, State, Collection, Scalar):
            rtype = None

        def bound(*args, **kwargs):
            body = _route_body_from_call(self.method, signature, args, kwargs)
            subject = instance._route_subject(name)
            context = _active_context()
            compiling = context is not None and context._lower_request is not None
            if compiling or isinstance(instance, State):
                ref = _operation(self.method, subject, body)
                result = _from_hint(Scalar if rtype in (None, Ref) else rtype, ref)
                if compiling:
                    return result
            else:
                request = OpRef(self.method, subject, body=body)
                if rtype is None:
                    result = request
                elif rtype is Ref:
                    result = Ref(request)
                else:
                    result = _from_hint(rtype, request)
            return _execute_route_result_if_needed(result, body)

        bound.__name__ = name
        bound.__doc__ = self.form.__doc__
        if signature.return_annotation is inspect.Signature.empty:
            signature = signature.replace(return_annotation=Value)
        bound.__signature__ = signature
        bound.__annotations__ = {key: param.annotation for key, param in signature.parameters.items()}
        bound.__annotations__["return"] = signature.return_annotation
        bound.__tc_route__ = self
        bound.__tc_instance__ = instance
        return bound


def _decorate(
    method: str,
    form: Optional[Callable[..., Any]] = None,
):
    if form is None:
        return lambda actual: Route(
            method=method.upper(),
            form=actual,
            source=_capture_source(actual),
        )
    if _is_method(form):
        return Route(
            method=method.upper(),
            form=form,
            source=_capture_source(form),
        )
    return _compile_opdef_callable(form, method=method.upper())


def get(
    form: Optional[Callable[..., Any]] = None,
):
    return _decorate("GET", form)


def put(
    form: Optional[Callable[..., Any]] = None,
):
    return _decorate("PUT", form)


def post(
    form: Optional[Callable[..., Any]] = None,
):
    return _decorate("POST", form)


def delete(
    form: Optional[Callable[..., Any]] = None,
):
    return _decorate("DELETE", form)


def _capture_source(form: Callable[..., Any]) -> str | None:
    try:
        return inspect.getsource(form)
    except (OSError, TypeError):
        return None


def _compile_opdef_callable(form: Callable[..., Any], *, method: str) -> OpDef:
    params = list(_signature(form).parameters.values())
    if params and params[0].name == "self":
        raise TypeError("expected a standalone callable, not a method")

    names, result = _invoke_opdef(form, params)
    return _finish_opdef(method, names, result, set(names))


def _invoke_opdef(form: Callable[..., Any], params: list[inspect.Parameter], subject=None):
    names = []
    args = [] if subject is None else [subject]
    kwargs = {}
    with _scoped_context(_lower_request) as cxt:
        for index, param in enumerate(params):
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                raise TypeError("variadic parameters are not supported in TinyChain operations")
            if param.name in _INJECTED_ROUTE_PARAM_NAMES:
                if subject is None:
                    raise TypeError(f"reserved parameter '{param.name}' is not supported in opdef callables")
                if index:
                    raise TypeError(f"reserved parameter '{param.name}' must be the first argument after self")
                value = cxt
            else:
                names.append(param.name)
                value = scalar_for_hint(param.name, param.annotation)

            if param.kind == param.KEYWORD_ONLY:
                kwargs[param.name] = value
            else:
                args.append(value)

        cxt._reserve(names)
        result = form(*args, **kwargs)
        if not isinstance(result, ContextResult):
            if cxt.form():
                result = cxt.result(result)
            elif isinstance(result, (Ref, OpRef, State)) or (params and not isinstance(result, OpDef)):
                result = autobox(result)
            elif isinstance(result, (dict, tuple, list)):
                boxed = autobox(result)
                if _lexical.is_symbolic(boxed):
                    result = boxed

    return names, result


def _opdef_from_method(method: str, arg_names: list[str], form: list[tuple[str, Scalar]]) -> OpDef:
    if method == "GET":
        key_name = arg_names[0] if arg_names else "key"
        return GetOpDef(key_name, form)
    if method == "PUT":
        key_name = arg_names[0] if len(arg_names) > 0 else "key"
        value_name = arg_names[1] if len(arg_names) > 1 else "value"
        return PutOpDef(key_name, value_name, form)
    if method == "POST":
        return PostOpDef(form)
    if method == "DELETE":
        key_name = arg_names[0] if arg_names else "key"
        return DeleteOpDef(key_name, form)
    raise ValueError(f"unsupported opdef method {method}")


def _finish_opdef(
    method: str,
    arg_names: list[str],
    result: object,
    allowed_inputs: set[str],
) -> OpDef:
    if isinstance(result, OpDef):
        _validate_opdef_method(method, result)
        opdef = result
    else:
        form = list(result.form) if isinstance(result, ContextResult) else []
        value = result.result if isinstance(result, ContextResult) else result
        _append_provider(form, "result", value, set(arg_names))
        opdef = _opdef_from_method(method, arg_names, form)

    _validate_opdef(opdef, allowed_inputs)
    return opdef


def _class_dependencies(cls: type, attributes) -> tuple[URI, ...]:
    deps: list[URI] = []
    class_deps = getattr(cls, "dependencies", ())
    if class_deps:
        deps.extend(class_deps)
    for value in attributes.values():
        if hasattr(value, "id") and callable(getattr(value, "id")):
            try:
                dep = value.id()
            except (TypeError, AttributeError):
                continue
            if dep not in deps:
                deps.append(dep)
    return tuple(deps)


class Library:
    """
    Canonical Library surface.

    Subclasses use class-level manifest metadata and route decorators.
    """

    publisher: str
    resource_name: str
    version: str
    _root = _LIB_ROOT_URI

    # Canonical identity metadata is class-authoritative and read-only on
    # instances: assigning it on an instance would create a misleading shadow
    # value that identity resolution (``_class_identity``) ignores.
    _IDENTITY_FIELDS = frozenset({"publisher", "resource_name", "version"})

    def __setattr__(self, name: str, value: object) -> None:
        if name in Library._IDENTITY_FIELDS:
            raise AttributeError(
                f"{name!r} is class-level Library identity metadata and is "
                "read-only on instances; declare it on the class"
            )
        object.__setattr__(self, name, value)

    def __init__(
        self,
        *,
        publisher: str | None = None,
        resource_name: str | None = None,
        name: str | None = None,
        version: str | None = None,
        authority: URI | str | None = None,
    ) -> None:
        cls = type(self)
        if cls is Library:
            raise TypeError(
                "Library must be subclassed with class publisher, resource_name, and version metadata"
            )

        if (
            publisher is not None
            or resource_name is not None
            or name is not None
            or version is not None
        ):
            raise TypeError(
                "Library manifest metadata must be declared on the class"
            )
        # Validate class-level identity eagerly, but do not copy it onto the
        # instance: ``publisher``/``resource_name``/``version`` remain
        # class-authoritative and are always resolved via ``_class_identity``.
        _class_identity(cls)
        self._initialize(None, authority)

    def _initialize(self, members, authority=None):
        # Construction and compilation entrypoints validate identity first.
        self.dependencies = self._dependencies(members)
        self.authority = authority or getattr(type(self), "authority", None)

    @classmethod
    def _dependencies(cls, members):
        return _class_dependencies(cls, vars(cls))

    @classmethod
    def _compile_subject(cls, original, members=None):
        return original if isinstance(original, cls) else cls()

    def _route_subject(self, name):
        # A Library may itself declare a route named "link".
        return Library.link(self).child(_segment("path", name)).absolute()

    @staticmethod
    def _encode_member(value):
        return value

    @classmethod
    def _declarations(cls, root):
        # Resolve shadowing before filtering for routes or persistent members.
        # Reading class dictionaries avoids invoking descriptors during compilation.
        declarations = {}
        for base in reversed(cls.__mro__):
            if base in (object, Library, root):
                continue
            if "__init__" in vars(base):
                raise TypeError(f"{root.__name__} subclasses must not define __init__")
            declarations.update(vars(base))
        return declarations

    @classmethod
    def _members(cls):
        from .classdef import Class

        members = {}
        for declared in getattr(cls, "classes", ()) or ():
            if not isinstance(declared, type) or not issubclass(declared, Class):
                raise TypeError("Library classes must contain tc.Class subclasses")
            name = declared.class_id().path.strip("/").split("/")[-2]
            if name in members:
                raise ValueError(f"duplicate Library member {name!r}")
            from .state.value import Link
            members[name] = Link(declared.class_id())
        for name, attr in cls._declarations(Library).items():
            if isinstance(attr, Route):
                if name in members:
                    raise ValueError(f"Library route {name!r} conflicts with a Class member")
                members[name] = attr
        return members

    def id(self) -> URI:
        return type(self).class_id()

    def link(self) -> URI:
        base = type(self).class_id()
        return base if self.authority is None else base.with_authority(self.authority)

    @classmethod
    def class_id(cls) -> URI:
        publisher, resource_name, version = _class_identity(cls)
        return cls._root.child(publisher, *resource_name.split("/"), version)


def compile_ir(library: Library | type[Library]) -> dict:
    """Compile a Library into a one-entry definition of typed authoring values."""

    library_cls = _library_class(library)
    _validate_library_class(library_cls)
    declarations = library_cls._members()
    subject = library_cls._compile_subject(library, declarations)
    members: dict[str, object] = {}
    for name, attr in declarations.items():
        result = _compile_opdef_route(attr, subject, allow_literal=True) if isinstance(attr, Route) else attr
        members[name] = library_cls._encode_member(result)

    return {str(library_cls.class_id()): members}


def _compile_opdef_route(route: Route, subject: object, *, allow_literal: bool = False):
    params = list(route._bound_signature().parameters.values())
    form = route.form
    if params and not any(param.name in _INJECTED_ROUTE_PARAM_NAMES for param in params):
        form = _autograph.transform(form, source=route.source)

    arg_names, result = _invoke_opdef(form, params, subject)
    if (
        allow_literal
        and not params
        and not isinstance(result, (ContextResult, OpDef, State, OpRef, Ref))
    ):
        return result

    allowed = _allowed_inputs(route.method, arg_names)
    return _finish_opdef(route.method, arg_names, result, allowed)


def _validate_opdef_method(method: str, opdef: OpDef) -> None:
    expected = opdef.method.upper()
    if expected != method.upper():
        raise ValueError(f"route method {method} does not match OpDef {expected}")


def _allowed_inputs(method: str, names: list[str]) -> set[str]:
    if method in ("GET", "DELETE"):
        return {names[0]} if names else {"key"}
    if method == "PUT":
        return set(names[:2]) if names else {"key", "value"}
    return set(names)


def _validate_opdef(opdef: OpDef, allowed_inputs: set[str]) -> None:
    opdef.validate()
    collisions = sorted({name for name, _ in opdef.form} & allowed_inputs)
    if collisions:
        names = ", ".join(f"${name}" for name in collisions)
        raise ValueError(f"OpDef provider(s) collide with invocation input(s): {names}")
    required: set[str] = set()
    opdef.requires(required)
    undefined = sorted(required - allowed_inputs)
    if undefined:
        refs = ", ".join(f"${name}" for name in undefined)
        raise ValueError(f"OpDef depends on undefined input(s): {refs}")


def install(
    library: Library | type[Library],
    *,
    wasm: pathlib.Path | None = None,
    remote: object | None = None,
    kernel: Optional[object] = None,
    data_dir: Optional[pathlib.Path] = None,
    token: object | None = None,
) -> None:
    """Install a library or service, raising an exception if the request fails."""
    from .executor import Executor
    from .host import Host

    library_cls = _library_class(library)
    _validate_library_class(library_cls)
    if wasm is not None and library_cls._root != _LIB_ROOT_URI:
        raise TypeError("WASM installation is supported only for Library")

    bearer = _bearer_token(token)
    if bearer is None and remote is None:
        raise ValueError("expected `token` for library installs")

    if wasm is None:
        from .classdef import _CLASS_ROOT_URI

        installs = [
            (_CLASS_ROOT_URI.path, cls.definition())
            for cls in (getattr(library_cls, "classes", ()) or ())
        ]
        installs.append((library_cls._root.path, compile_ir(library)))
        headers = ()
    else:
        installs = [(_LIB_ROOT_URI.path, wasm)]
        headers = (("content-type", "application/wasm"),)

    def submit(request, headers):
        for root, body in installs:
            request("PUT", root, body=body, headers=headers)

    if remote is not None:
        host = remote if isinstance(remote, Host) else Host(str(remote))
        authorization = (("authorization", f"Bearer {bearer}"),) if bearer else ()
        submit(host.request, (*headers, *authorization))
    else:
        with _kernel_for_library_install(kernel=kernel, data_dir=data_dir, token=token) as kernel:
            submit(Executor(kernel=kernel, bearer_token=bearer).dispatch, headers)


@contextmanager
def _kernel_for_library_install(
    *,
    kernel: object | None,
    data_dir: pathlib.Path | None,
    token: object | None,
) -> Iterator[object]:
    if kernel is not None:
        yield kernel
        return

    if data_dir is None:
        raise ValueError("expected either `kernel` or `data_dir`")

    from . import _local

    kernel = _local.local_kernel(data_dir=str(data_dir), token=token)
    try:
        yield kernel
    finally:
        kernel.shutdown()
