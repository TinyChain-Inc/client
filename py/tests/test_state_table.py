import pytest

import tinychain as tc

from .support import inspect_ir


def schema():
    return tc.collection.table.Schema(
        [tc.collection.table.Column("id", tc.U64)],
        [tc.collection.table.Column("name", tc.String)],
    ).create_index("by_name", ["name"])


def test_table_literal_uses_canonical_payload():
    rows = [[1, "one"], [2, "two"]]
    table = tc.collection.Table(schema(), rows)
    rows.clear()
    assert list(table) == [(1,), (2,)]
    assert list(table.items()) == [((1,), [1, "one"]), ((2,), [2, "two"])]


def test_schema_requires_a_key():
    with pytest.raises(ValueError, match="at least one key"):
        tc.collection.table.Schema([])


def test_table_rejects_invalid_payload_shapes():
    with pytest.raises(TypeError, match="each Table row"):
        tc.collection.Table(schema(), [1])


def test_table_symbolic_routes_and_typed_results():
    table = tc.collection.Table(tc.state.IdRef("table"))

    assert isinstance(table[[1]], tc.state.scalar.Tuple)
    assert inspect_ir(table[[1]]) == ('GET', '$table', [1])
    assert inspect_ir(table.contains([1])) == ('GET', '$table/contains', [1])
    assert inspect_ir(table.columns()) == ('GET', '$table/columns', None)
    assert inspect_ir(table.count()) == ('GET', '$table/count', None)
    assert inspect_ir(table.is_empty()) == ('GET', '$table/is_empty', None)
    assert inspect_ir(table.key_columns()) == ('GET', '$table/key_columns', None)
    assert inspect_ir(table.key_names()) == ('GET', '$table/key_names', None)
    assert isinstance(table.limit(1), tc.collection.Table)
    assert inspect_ir(table.limit(1)) == ('GET', '$table/limit', 1)
    assert inspect_ir(table.order_by(["name"], reverse=True)) == ('GET', '$table/order', [['name'], True])
    assert inspect_ir(table.select(["name"])) == ('GET', '$table/select', ['name'])


def test_table_slice_bounds_are_tagged_and_half_open():
    table = tc.collection.Table(tc.state.IdRef("table"))
    assert inspect_ir(table.where(id=slice(1, 3))) == (
        "GET", "$table", {"id": {"start": ["in", 1], "end": ["ex", 3]}},
    )
    assert inspect_ir(table.where(id=slice(None, 3))) == (
        "GET", "$table", {"id": {"start": None, "end": ["ex", 3]}},
    )
    assert inspect_ir(table.where(id=slice(tc.state.IdRef("start"), None, 1))) == (
        "GET", "$table", {"id": {"start": ["in", ("ID", "start")], "end": None}},
    )
    assert inspect_ir(table.where(id=(None, None))) == ("GET", "$table", {"id": [None, None]})
    assert inspect_ir(table.where(id=tc.state.IdRef("key"))) == (
        "GET", "$table", {"id": {"eq": ("ID", "key")}},
    )
    full = table.where()
    assert full is not table
    assert inspect_ir(full) == ('GET', '$table', None)
    with pytest.raises(ValueError, match="unit step"):
        table.where(id=slice(1, 3, 2))


def test_table_selected_writes_address_the_original_owner():
    table = tc.collection.Table(tc.state.IdRef("table"))
    selected = table.where(id=slice(1, 3))
    selector = {"id": {"start": ["in", 1], "end": ["ex", 3]}}
    assert inspect_ir(selected.update(name="updated")) == ('PUT', '$table', [selector, {'name': 'updated'}])
    assert inspect_ir(selected.truncate()) == ('DELETE', '$table', selector)
    assert inspect_ir(table.where().update(name="updated")) == ('PUT', '$table', [None, {'name': 'updated'}])

    with tc.scoped_context() as context:
        bound = context.bind("selected", selected)
        assert inspect_ir(bound.truncate()) == ('DELETE', '$table', selector)

    for transform, target, key in (
        (lambda view: view.where(id=1), "$_tmp0", {"id": 1}),
        (lambda view: view.where(), "$_tmp0", None),
        (lambda view: view.order_by(["id"]), "$_tmp1", None),
        (lambda view: view.select(["id", "name"]), "$_tmp1", None),
        (lambda view: view.limit(1), "$_tmp1", None),
        (lambda view: tc.after(tc.state.id("ready"), view), "$_tmp0", None),
    ):
        with tc.scoped_context():
            result = transform(selected).update(name="invalid")
        assert inspect_ir(result) == ('PUT', target, [key, {'name': 'invalid'}])


def test_table_mutations_use_native_verb_refs():
    table = tc.collection.Table(tc.state.IdRef("table"))
    assert inspect_ir(table.insert([1], ["one"])) == ('PUT', '$table', [None, [[1], ['one']]])
    assert inspect_ir(table.upsert([1], ["one"])) == ('PUT', '$table', [[1], ['one']])
    assert inspect_ir(table.update(name="updated")) == ('PUT', '$table', [None, {'name': 'updated'}])
    assert inspect_ir(table.delete([1])) == ('DELETE', '$table', [1])
    assert inspect_ir(table.truncate()) == ('DELETE', '$table', None)

    for key in (None, [], {}, tc.state.Scalar(tc.state.Scalar(None))):
        with pytest.raises(ValueError):
            table.insert(key, ["one"])
        with pytest.raises(ValueError):
            table.delete(key)
        with pytest.raises(ValueError):
            table.upsert(key, {"name": "wide"})
