import pytest

import tinychain as tc

from .support import inspect_ir


@pytest.mark.parametrize("literal", [{}, {"value": 7}, [], [7], tc.Tuple[tc.Value]([7])])
@pytest.mark.parametrize("control", ["cond", "while"])
def test_control_result_typing_preserves_reference(literal, control):
    boxed = tc.state.autobox(literal)
    if control == "cond":
        reference = tc.state.Cond(tc.state.IdRef("condition"), boxed, boxed)
    else:
        callback = tc.state.autobox(tc.state.PostOpDef([("result", tc.state.id("state"))]))
        reference = tc.state.While(callback, callback, boxed)

    result = tc.state.autobox(reference)
    assert type(result) is type(boxed)
    assert tc.uri(result) == tc.uri(boxed)
    assert tc.state.form_of(result) is reference
    with pytest.raises(TypeError):
        iter(result)

    with pytest.raises(TypeError, match="lexical Context"):
        result.len()

    with tc.scoped_context() as cxt:
        length = result.len()

    (name, value), = cxt.form()
    assert tc.state.form_of(value) is reference
    assert tc.state.form_of(length).subject == f"${name}/len"


@pytest.mark.parametrize("form", ["value", "typed", "boxed"])
def test_map_and_tuple_literal_iteration_helpers(form):
    mapping = {"a": 1, "b": 2}
    elements = [1, "x", True]
    if form == "value":
        m, t = tc.Map(mapping), tc.Tuple(elements)
    elif form == "typed":
        m, t = tc.Map[tc.Number](mapping), tc.Tuple[tc.Value](elements)
    else:
        m, t = tc.state.autobox(tc.Map(mapping)), tc.state.autobox(tc.Tuple(elements))

    assert list(m) == ["a", "b"]
    assert list(m.keys()) == list(mapping)
    assert [inspect_ir(value) for value in m.values()] == list(mapping.values())
    assert [(key, inspect_ir(value)) for key, value in m.items()] == list(mapping.items())
    assert {key: inspect_ir(value) for key, value in dict(m).items()} == mapping
    assert [inspect_ir(value) for value in t] == elements
    assert inspect_ir(t[-2]) == 'x'
    assert inspect_ir(t[-2:]) == ["x", True]
    assert tc.uri(t + t) == tc.uri(t)
    assert tc.uri(t + tc.Tuple([])) == tc.uri(tc.Tuple)
    with pytest.raises(ValueError):
        t[0.5:2]

    if form == "value":
        assert len(t) == 3
        with pytest.raises(KeyError):
            m["missing"]
    with pytest.raises(IndexError):
        t[len(elements)]


def test_symbolic_truth_requires_control_flow():
    with pytest.raises(TypeError):
        bool(tc.state.id("x"))
    assert bool(tc.Bool(True))
    assert not tc.Tuple([])

    for kind in (tc.BTree, tc.Table):
        left = tc.state.scalar_for_hint("left", kind)
        right = tc.state.scalar_for_hint("right", kind)
        with pytest.raises(TypeError):
            left == right
        with pytest.raises(TypeError):
            left != right


def test_literal_comparisons_respect_value_types():
    assert tc.String("abc") == "abc"
    ordered = tc.String("abc") < tc.String("abcd")
    assert isinstance(ordered, tc.Bool) and ordered
    assert tc.Link("/example") != tc.String("/example")
    assert tc.Bytes(b"abc") == b"abc"
    assert tc.Null().eq(None)
    assert tc.Value(3) == tc.F64(3)
    assert tc.Tuple[tc.Value]([1, 2]) == tc.Tuple([1, 2])


def test_scalar_method_handles_build_typed_refs():
    subject = tc.URI("lib", "acme", "foo", "1.0.0").path
    matmul = tc.URI("class", "tinychain", "numeric", "0.1.0", "matmul").path
    assert inspect_ir(tc.state.Get(subject)(tc.state.Null())) == ("GET", subject, None)
    assert inspect_ir(tc.state.Put(subject)(tc.String("k"), tc.Number(3))) == ("PUT", subject, ["k", 3])
    assert inspect_ir(tc.state.Post(matmul)({"transpose_a": tc.Number(False)})) == (
        "POST", matmul, {"transpose_a": False},
    )
    assert inspect_ir(tc.state.Delete(subject)(tc.String("k"))) == ("DELETE", subject, "k")


def test_scalar_method_handles_have_distinct_hashes_and_typed_args():
    subject = tc.URI("lib", "acme", "foo", "1.0.0").path

    assert hash(tc.state.Get(subject)) != hash(tc.state.Put(subject))
    assert hash(tc.state.Post(subject)) != hash(tc.state.Delete(subject))

    for verb in (tc.state.Get, tc.state.Delete):
        with pytest.raises(TypeError):
            verb(subject)(tc.state.id("k"))

    tensor = tc.Tensor(tc.state.IdRef("x"))
    with pytest.raises(TypeError):
        tc.state.Put(subject)(tensor, tc.Number(1))

    with pytest.raises(TypeError):
        tc.state.Post(subject)({"x": 1})

    assert inspect_ir(tc.state.Put(subject)(tc.String("k"), tensor)) == ("PUT", subject, ["k", ("ID", "x")])
    assert inspect_ir(tc.state.Post(subject)({"x": tensor})) == ("POST", subject, {"x": ("ID", "x")})


def test_opdef_walk_leaves_collection_contents_opaque():
    tensor = tc.Tensor.dense("u64", [2], [3, 4])
    op = tc.state.PostOpDef([("x", {"a": 1, "b": [2, tensor]}), ("y", 5)])
    numbers = [tc.state.form_of(item) for item in op.walk_scalars() if isinstance(item, tc.Number)]
    assert numbers == [1, 2, 5]


def test_number_literal_arithmetic_methods():
    assert tc.state.form_of(tc.Number(8) + 2) == 10
    assert tc.state.form_of(tc.Number(8) - 3) == 5
    assert tc.state.form_of(tc.Number(8) * 2) == 16
    assert tc.state.form_of(tc.Number(8) / 4) == 2
    assert tc.state.form_of(tc.Number(5) / 2) == 2.5
    with pytest.raises(ZeroDivisionError):
        tc.Number(5) / 0
    equal = tc.state.autobox(tc.F32(1)).eq(tc.I64(1))
    greater = tc.state.autobox(tc.Number(2)).gt(tc.F32(1.5))
    assert tc.state.form_of(tc.state.form_of(equal)) is True
    assert tc.state.form_of(tc.state.form_of(greater)) is True

    assert tc.state.form_of(2 + tc.Number(8)) == 10
    assert tc.state.form_of(20 - tc.Number(8)) == 12
    assert tc.state.form_of(3 * tc.Number(8)) == 24
    assert tc.state.form_of(64 / tc.Number(8)) == 8

    value = tc.F32(16_777_216) + tc.F32(1)
    assert isinstance(value, tc.F32)
    assert tc.state.form_of(value) == 16_777_216


def test_number_dtype_subclasses_construct_and_validate():
    assert isinstance(tc.I64(3), tc.Integer)
    assert isinstance(tc.U64(3), tc.Integer)
    assert isinstance(tc.F32(3.5), tc.Float)
    assert isinstance(tc.F64(2), tc.Float)

    with pytest.raises(ValueError, match="u64 cannot be negative"):
        tc.U64(-1)

    with pytest.raises(TypeError, match="expected integer value"):
        tc.I64(3.5)


def test_complex_methods_are_subclass_only():
    n = tc.Number(4)
    assert not hasattr(n, "conjugate")
    assert not hasattr(n, "exp")
    assert not hasattr(n, "log")

    z = tc.Complex(2 + 3j)
    assert tc.state.form_of(z.conjugate()) == (2 - 3j)

    expz = tc.state.form_of(z.exp())
    logz = tc.state.form_of(z.log())
    assert isinstance(expz, complex)
    assert isinstance(logz, complex)


def test_value_type_uri_hierarchy_is_parent_appended():
    assert tc.state.Value.__uri__.path == tc.URI("state", "scalar", "value").path
    assert tc.state.Number.__uri__.path == tc.URI(tc.state.Value, "number").path
    assert tc.state.Float.__uri__.path == tc.URI(tc.state.Number, "float").path
    assert tc.state.F32.__uri__.path == tc.URI(tc.state.Float, "32").path
    assert tc.state.Complex.__uri__.path == tc.URI(tc.state.Number, "complex").path
    assert tc.state.C128.__uri__.path == tc.URI(tc.state.Complex, "64").path


def test_link_literals_validate_the_scheme():
    link = tc.state.autobox(tc.URI("lib", "acme", "foo", "1.0.0"))
    assert tc.state.subject_of(link) == "/lib/acme/foo/1.0.0"
    with pytest.raises(ValueError):
        tc.Link("ftp://example.com/x")


def test_number_deferred_arithmetic_builds_oprefs():
    with tc.scoped_context() as cxt:
        x = tc.state.id("x")
        deferred_form = tc.state.form_of(x.add(1))
        assert isinstance(deferred_form, tc.state.TCRef)
        deferred_ref_form = tc.state.form_of(deferred_form)
        assert isinstance(deferred_ref_form, tc.state.OpRef)
        deferred = tc.Number(deferred_ref_form)
        add = deferred + 2
        sub = deferred - 2
        mul = deferred * 2
        div = deferred / 2

        cxt.bind("add", add)
        cxt.bind("sub", sub)
        cxt.bind("mul", mul)
        cxt.bind("div", div)

        assert isinstance(add.op, tc.state.OpRef)
        assert isinstance(sub.op, tc.state.OpRef)
        assert isinstance(mul.op, tc.state.OpRef)
        assert isinstance(div.op, tc.state.OpRef)

        assert add.op.subject.endswith("/add")
        assert sub.op.subject.endswith("/sub")
        assert mul.op.subject.endswith("/mul")
        assert div.op.subject.endswith("/div")
        for expr in (add, sub, mul, div):
            assert inspect_ir(expr) == ('POST', expr.op.subject, {'r': 2})


def test_state_rejects_context_instance_state() -> None:
    with pytest.raises(AttributeError, match="Context"):
        tc.state.Scalar()._ctx = tc.Context()


def test_reduce_infers_item_binding_name_from_reducer_inputs():
    op = tc.state.PostOpDef([
        ("x2", tc.state.id("x") + tc.state.id("x")),
        ("result", tc.state.id("x2") + tc.state.id("x2")),
    ])

    with tc.scoped_context() as cxt:
        items = tc.state.autobox([1])
        cxt.bind("items", items)
        reduced = items.reduce(op=op, value={})
    method, subject, params = inspect_ir(reduced)
    assert method == "POST"

    assert subject.endswith("/reduce")
    assert params["item_name"] == "x"


def test_reduce_infers_item_from_native_arguments_with_control_binders():
    from tinychain.state.scalar.reduce import infer_reduce_item_name

    callback = tc.state.PostOpDef([
        ("local", tc.state.GetOpRef("$bound/read", tc.state.GetOpRef("$row/read"))),
    ])
    reducer = tc.state.PostOpDef([
        ("capture", tc.state.IdRef("external")),
        ("payload", tc.state.Scalar({"$external/read": 1})),
        ("result", tc.state.ForEach(tc.state.autobox([1]), tc.state.autobox(callback), "bound")),
    ])

    assert infer_reduce_item_name(reducer, {}) == "row"


@pytest.mark.parametrize("item_name", ["", "bad name", "bad/name"])
def test_reduce_rejects_invalid_explicit_item_name(item_name):
    op = tc.state.PostOpDef([
        ("result", tc.state.id("x")),
    ])

    with tc.scoped_context() as cxt:
        items = tc.state.autobox([1])
        cxt.bind("items", items)

        with pytest.raises((TypeError, ValueError)):
            items.reduce(op=op, value={}, item_name=item_name)


def test_reduce_rejects_ambiguous_item_binding():
    op = tc.state.PostOpDef([
        ("xa", tc.state.id("x").add(1)),
        ("ya", tc.state.id("y").add(1)),
        ("result", tc.state.id("xa") + tc.state.id("ya")),
    ])

    with tc.scoped_context() as cxt:
        items = tc.state.autobox([1])
        cxt.bind("items", items)

        with pytest.raises(TypeError, match="ambiguous"):
            items.reduce(op=op, value={})


def test_autobox_preserves_non_scalar_state_instances():
    collection = tc.state.Collection({"k": tc.Number(1)})
    boxed = tc.state.autobox(collection)

    assert isinstance(boxed, tc.state.Collection)
    assert boxed is collection


def test_autobox_numpy_array_to_tensor_state():
    import numpy as np

    matrix = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    boxed = tc.state.autobox(matrix.T)

    assert isinstance(boxed, tc.Tensor)
    assert boxed.dtype == str(tc.URI(tc.state.F32))
    assert boxed.shape == [2, 2]
    assert tc.state.form_of(boxed)[1] == (1.0, 3.0, 2.0, 4.0)
    assert tc.state.autobox(np.asarray(7)).shape == []

    for dtype, number_type in ((np.complex64, tc.state.C64), (np.complex128, tc.state.C128)):
        values = [1 + 2j, 3 - 4j]
        boxed = tc.state.autobox(np.array(values, dtype=dtype))
        assert boxed.schema == [str(tc.URI(number_type)), [2]]
        assert tc.state.form_of(boxed)[1] == tuple(values)

    assert tc.Tensor.dense("complex64", [1], [1j]).dtype == str(tc.URI(tc.state.C128))

    def unread():
        pytest.fail("dense Tensor input consumed before admission")
        yield

    oversized = np.broadcast_to(matrix[0, 0], (1 << 24,))
    with pytest.raises(ValueError):
        tc.state.autobox(oversized)
    with pytest.raises(ValueError):
        tc.Tensor.dense("f32", oversized.shape, unread())
