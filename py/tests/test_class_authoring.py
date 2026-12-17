from __future__ import annotations

import pytest

import tinychain as tc

from .support import inspect_ir


class Point(tc.Class, tc.Map):
    publisher = "example-devco"
    resource_name = "point"
    version = "1.0.0"
    dimensions = 2

    @tc.get
    def label(self) -> tc.String:
        return "point"

    @tc.post
    def translate(self, dx: tc.Number, dy: tc.Number) -> tc.Map:
        return {"dx": dx, "dy": dy}


class NamedPoint(Point):
    publisher = "example-devco"
    resource_name = "named-point"
    version = "1.0.0"
    name = "origin"

    @property
    def local_label(self):
        return "Python property"

    @tc.get
    def label(self) -> tc.String:
        return "named point"


def test_class_definition_encodes_native_and_user_parents_canonically():
    base = Point.definition()
    derived = NamedPoint.definition()
    base_id, base_body = next(iter(base.items()))
    _, derived_body = next(iter(derived.items()))
    assert base_id == "/class/example-devco/point/1.0.0"
    assert tc.state.form_of(base_body["parent"]) == str(tc.Map.__uri__)
    assert "extends" not in Point.__dict__
    assert set(base_body["prototype"]) == {"dimensions", "label", "translate"}
    assert tc.state.form_of(derived_body["parent"]) == base_id
    assert set(derived_body["prototype"]) == {"name", "label"}


def test_class_construction_and_bound_methods_are_one_deferred_plan():
    point = NamedPoint(name="home")
    assert inspect_ir(point) == ('POST', NamedPoint.class_id().path, {'name': 'home'})
    with tc.backend(mode="deferred"):
        with tc.scoped_context():
            translated = point.translate(dx=1, dy=2)
    assert isinstance(translated, tc.Map)
    assert inspect_ir(translated.op) == ('POST', '$_tmp0/translate', {'dx': 1, 'dy': 2})
    with tc.backend(mode="deferred"), tc.scoped_context():
        assert isinstance(point.label(), tc.String)


def test_class_inherited_data_and_missing_member_are_typed():
    point = NamedPoint()
    assert point.local_label == "Python property"
    with tc.scoped_context() as context:
        dimensions = point.dimensions
    assert inspect_ir(dimensions) == ('GET', '$_tmp0/dimensions', None)
    assert inspect_ir(context.value("_tmp0")) == inspect_ir(point)
    with pytest.raises(tc.MissingClassMember, match="unknown"):
        point.unknown


def test_class_rejects_invalid_parent_and_method_data_kind_override():
    with pytest.raises(tc.InvalidClassParent):
        class MissingParent(tc.Class):
            publisher = "example-devco"
            resource_name = "missing-parent"
            version = "1.0.0"

    with pytest.raises(tc.UnsupportedClassOverride, match="label"):
        class InvalidOverride(Point):
            publisher = "example-devco"
            resource_name = "invalid-override"
            version = "1.0.0"
            label = "not a method"


def test_library_manifest_links_separately_installed_classes():
    from tinychain.library import compile_ir

    class Geometry(tc.Library):
        publisher = "example-devco"
        resource_name = "geometry"
        version = "1.0.0"
        classes = (Point, NamedPoint)

    manifest = compile_ir(Geometry)
    members = manifest[Geometry.class_id().path]
    assert set(members) == {"point", "named-point"}
    assert inspect_ir(members["point"]) == Point.class_id().path
    assert inspect_ir(members["named-point"]) == NamedPoint.class_id().path

    class Collision(Geometry):
        @tc.get
        def point(self):
            return "conflict"

    with pytest.raises(ValueError, match="conflicts with a Class member"):
        compile_ir(Collision)

    class Duplicate(Geometry):
        classes = (Point, Point)

    with pytest.raises(ValueError, match="duplicate Library member"):
        compile_ir(Duplicate)
