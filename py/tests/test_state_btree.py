from contextlib import nullcontext

import pytest

import tinychain as tc

from .support import inspect_ir


def test_btree_is_collection_not_scalar():
    btree = tc.collection.BTree(tc.state.IdRef("btree"))

    assert isinstance(btree, tc.state.Collection)
    assert not isinstance(btree, tc.state.Scalar)


def test_btree_slice_emits_symbolic_get_opref():
    btree = tc.collection.BTree(tc.state.IdRef("btree"))

    sliced = btree.slice("b", "d", reverse=True)
    assert isinstance(sliced, tc.collection.BTree)
    assert inspect_ir(sliced) == ('GET', '$btree', {'end': 'd', 'reverse': True, 'start': 'b'})

    sliced_form = tc.state.form_of(sliced)
    assert isinstance(sliced_form, tc.state.TCRef)
    assert isinstance(tc.state.form_of(sliced_form), tc.state.GetOpRef)


@pytest.mark.parametrize("deferred", [False, True])
def test_btree_literal_and_context_staging(deferred):
    with tc.backend(mode="deferred") if deferred else nullcontext():
        btree = tc.collection.BTree([
            ("key", "/state/scalar/value/string"),
            ("score", tc.F32),
        ])
        assert inspect_ir(btree) == [[["key", tc.URI(tc.String)], ["score", tc.URI(tc.F32)]], []]

        with tc.scoped_context() as ctx:
            method, subject, key = inspect_ir(btree.contains(["a", 1.5]))
            assert method == "GET"
            assert subject.startswith("$_") and subject.endswith("/contains")
            assert key == ["a", 1.5]
            assert len(list(ctx.form())) == 1


@pytest.mark.parametrize("schema", [[], ["key"], [("key",)]])
def test_btree_rejects_invalid_schema_column_shape(schema):
    with pytest.raises(TypeError):
        tc.collection.BTree(schema)


def test_btree_contains_emits_symbolic_get_opref():
    btree = tc.collection.BTree(tc.state.IdRef("btree"))

    contains = btree.contains(["a"])
    assert isinstance(contains, tc.state.Scalar)
    assert inspect_ir(contains) == ('GET', '$btree/contains', ['a'])

    contains_form = tc.state.form_of(contains)
    assert isinstance(contains_form, tc.state.TCRef)
    assert isinstance(tc.state.form_of(contains_form), tc.state.GetOpRef)


def test_btree_count_and_is_empty_emit_symbolic_get_oprefs():
    btree = tc.collection.BTree(tc.state.IdRef("btree"))

    count = btree.count()
    assert isinstance(count, tc.state.Scalar)
    assert inspect_ir(count) == ('GET', '$btree/count', None)

    count_form = tc.state.form_of(count)
    assert isinstance(count_form, tc.state.TCRef)
    assert isinstance(tc.state.form_of(count_form), tc.state.GetOpRef)

    empty = btree.is_empty()
    assert isinstance(empty, tc.state.Scalar)
    assert inspect_ir(empty) == ('GET', '$btree/is_empty', None)

    empty_form = tc.state.form_of(empty)
    assert isinstance(empty_form, tc.state.TCRef)
    assert isinstance(tc.state.form_of(empty_form), tc.state.GetOpRef)


def test_btree_insert_and_delete_emit_symbolic_write_oprefs():
    btree = tc.collection.BTree(tc.state.IdRef("btree"))

    insert = btree.insert(["a"])
    assert isinstance(insert, tc.state.Scalar)
    assert inspect_ir(insert) == ('PUT', '$btree', [None, ['a']])

    insert_form = tc.state.form_of(insert)
    assert isinstance(insert_form, tc.state.TCRef)
    assert isinstance(tc.state.form_of(insert_form), tc.state.PutOpRef)

    delete = btree.delete(["a"])
    assert isinstance(delete, tc.state.Scalar)
    assert inspect_ir(delete) == ('DELETE', '$btree', ['a'])

    delete_form = tc.state.form_of(delete)
    assert isinstance(delete_form, tc.state.TCRef)
    assert isinstance(tc.state.form_of(delete_form), tc.state.DeleteOpRef)
