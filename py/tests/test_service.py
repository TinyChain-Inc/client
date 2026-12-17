from pathlib import Path

import pytest

import tinychain as tc
from tinychain.library import compile_ir

from .support import inspect_ir


class Example(tc.Service):
    publisher = "example-devco"
    resource_name = "btree"
    version = "1.0.0"
    label = "native"
    data = tc.chain.Sync(tc.collection.BTree([["key", "/state/scalar/value/number"]]))

    @tc.get
    def count(self, cxt, key):
        return self.data.count()

    @tc.put
    def insert(self, cxt, key, value):
        return self.data._put(value, key=key)

    @tc.post
    def append(self, cxt, key, value):
        return self.data._put(value, key=key)


def test_service_definition_uses_class_declarations():
    definition = inspect_ir(compile_ir(Example))
    instance = Example()
    instance.label = "not the definition"
    assert inspect_ir(compile_ir(instance)) == definition
    assert definition[Example.class_id().path]["label"] == "native"
    assert tc.state.form_of(instance.data.count()).subject == str(instance.id().child("data", "count"))


def test_service_inheritance_and_delete():
    class Child(Example):
        label = "child"

        @tc.delete
        def remove(self, cxt, key):
            return self.data.delete(key)

    body = compile_ir(Child)[str(Child.class_id())]
    assert inspect_ir(body["label"]) == "child"
    assert {"count", "insert", "append", "remove", "data"} <= body.keys()
    assert inspect_ir(body["remove"]) == ("DELETE", ("key",), [
        ("result", ("DELETE", "$self/data", ("ID", "key"))),
    ])
    with tc.backend(mode="deferred"):
        call = Child().count(key=None)
    assert tc.state.form_of(call).path.endswith("/count")


@pytest.mark.parametrize("subject", [
    tc.Tensor.dense("u64", [1], [1]),
    tc.Tensor.dense("u64", [1], []),
    tc.Tensor.sparse("u64", [1], []),
    tc.collection.BTree(tc.state.IdRef("tree")),
    tc.collection.BTree([["key", "/state/scalar/value/number"]], [[1]]),
])
def test_sync_rejects_values_and_symbolic_collections(subject):
    with pytest.raises((TypeError, ValueError)):
        tc.chain.Sync(subject)


def test_service_rejects_bare_collection_and_constructor():
    class Bare(Example):
        data = tc.collection.BTree([["key", "/state/scalar/value/number"]])

    class Constructed(Example):
        def __init__(self):
            super().__init__()

    for cls in (Bare, Constructed):
        with pytest.raises(TypeError):
            compile_ir(cls)


def test_service_dependencies_and_scalar_self_binding():
    class Dependency(tc.Library):
        publisher = "example-devco"
        resource_name = "dependency"
        version = "1.0.0"

        @tc.get
        def echo(self, cxt, key):
            return key

    class Label(tc.String):
        def __init__(self, *, text):
            super().__init__(text)

    class Dependent(Example):
        dependency = Dependency()
        label = Label(text="native")

        @tc.get
        def echo(self, cxt, key):
            return self.dependency.echo(key=key)

        @tc.get
        def name_value(self, cxt, key):
            return self.label

        @tc.get
        def nested_call(self, key):
            return self.count(key=key)

    assert type(Dependent().label) is Label
    definition = compile_ir(Dependent)[str(Dependent.class_id())]
    echo, = tc.state.form_of(definition["echo"]).form
    name_value, = tc.state.form_of(definition["name_value"]).form
    nested_call, = tc.state.form_of(definition["nested_call"]).form
    assert inspect_ir(echo[1]) == ("GET", Dependency.class_id().child("echo").path, ("ID", "key"))
    assert inspect_ir(name_value[1]) == ("GET", "$self/label", None)
    assert inspect_ir(nested_call[1]) == ("GET", "$self/count", ("ID", "key"))
    assert Dependency.class_id() in Dependent().dependencies
    class Inherited(Dependent):
        pass

    assert Dependency.class_id() in Inherited().dependencies


def test_service_rejects_wasm_before_io():
    with pytest.raises(TypeError, match="only for Library"):
        tc.install(Example, wasm=Path("absent.wasm"))


def test_compilation_discovers_once_and_binds_only_symbolic_members(monkeypatch):
    instance = Example()
    instance.data = "instance mutation"
    original_members = Example._members.__func__
    original_bind = tc.chain.Sync._bind
    discoveries = []
    paths = []

    def members(cls):
        discoveries.append(cls)
        return original_members(cls)

    def bind(sync, path):
        paths.append(path)
        return original_bind(sync, path)

    monkeypatch.setattr(Example, "_members", classmethod(members))
    monkeypatch.setattr(tc.chain.Sync, "_bind", bind)
    definition = compile_ir(instance)[Example.class_id().path]
    assert inspect_ir(definition["count"]) == ("GET", ("key",), [("result", ("GET", "$self/data/count", None))])
    assert discoveries == [Example]
    assert paths == ["$self/data"]

    discoveries.clear()
    paths.clear()
    assert inspect_ir(Example.count.opdef(instance)) == inspect_ir(definition["count"])
    assert discoveries == [Example]
    assert paths == ["$self/data"]

    class Invalid(Example):
        publisher = ""

    discoveries.clear()
    for action in (Invalid, lambda: compile_ir(Invalid), lambda: Invalid.count.opdef(Invalid)):
        with pytest.raises(TypeError, match="requires class"):
            action()
    assert discoveries == []


def test_library_compiles_visible_routes_and_literal_results(monkeypatch):
    marker = "class literal"
    subjects = []

    class Plain(tc.Library):
        publisher = "example-devco"
        resource_name = "plain"
        version = "1.0.0"
        literal_value = marker

        @tc.get
        def literal(self):
            subjects.append(self)
            return self.literal_value

        @tc.get
        def echo(self, cxt, key):
            return key

    class Child(Plain):
        resource_name = "child"

        @tc.post
        def echo(self, value: tc.Number):
            return value

    discoveries = []
    original_members = Plain._members.__func__

    def members(cls):
        discoveries.append(cls)
        return original_members(cls)

    monkeypatch.setattr(Plain, "_members", classmethod(members))
    for _ in range(2):
        assert compile_ir(Plain)[str(Plain.class_id())]["literal"] == marker
    assert discoveries == [Plain, Plain]
    assert subjects[0] is not subjects[1]
    discoveries.clear()
    Plain.echo.opdef(Plain())
    assert discoveries == []
    instance = Plain()
    instance.literal_value = "instance literal"
    assert compile_ir(instance)[str(Plain.class_id())]["literal"] == instance.literal_value
    routes = compile_ir(Child)[str(Child.class_id())]
    assert routes["literal"] == marker
    assert isinstance(routes["echo"], tc.state.PostOpDef)
    with tc.backend(mode="deferred"):
        assert Child().literal().path == Child.class_id().child("literal").path

    class Hidden(Child):
        echo = None

    assert compile_ir(Hidden)[str(Hidden.class_id())] == {"literal": marker}

    class Invalid(Plain):
        classes = (object,)

    Invalid()  # Class declarations are validated when compiling, not constructing.
    with pytest.raises(TypeError, match="Class subclasses"):
        compile_ir(Invalid)


def test_bound_service_collection_uses_a_canonical_link_subject():
    from tinychain.state.value import Link

    instance = Example()
    address = str(instance.id().child("data"))
    assert isinstance(tc.state.form_of(instance.data), Link)
    assert inspect_ir(instance.data) == address
    assert tc.state.form_of(instance.data.count()).subject == address + "/count"

    class Invalid(Example):
        @tc.post
        def check(self, cxt):
            return 1 if self.data else 0

    with pytest.raises(TypeError):
        compile_ir(Invalid)
