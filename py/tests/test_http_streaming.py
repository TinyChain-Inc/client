import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import tinychain as tc
from tinychain.library import compile_ir

from .support import inspect_ir


@contextmanager
def serve(respond):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_GET(self):
            respond(self)

        do_POST = do_GET
        do_PUT = do_GET

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def body_response(body, status=200, content_type="application/json"):
    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    return respond


def unfinished_response(prefix, closed):
    def respond(handler):
        handler.send_response(200)
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        handler.wfile.write(f"{len(prefix):x}\r\n".encode() + prefix + b"\r\n")
        handler.wfile.flush()

        handler.connection.settimeout(5)
        try:
            if not handler.connection.recv(1):
                closed.set()
        except ConnectionResetError:
            closed.set()
        handler.close_connection = True

    return respond


def test_http_wasm_install_checks_file_size_before_upload(tmp_path):
    class Example(tc.Library):
        publisher = "example-devco"
        resource_name = "wasm-upload"
        version = "1.0.0"

    uploads = []

    def respond(handler):
        uploads.append(handler.rfile.read(int(handler.headers["Content-Length"])))
        body_response(b"", status=204)(handler)

    wasm = tmp_path / "module.wasm"
    module = b"\x00asm\x01\x00\x00\x00" + b"x" * (256 * 1024)
    wasm.write_bytes(module)
    with serve(respond) as endpoint:
        host = tc.Host(endpoint, max_materialization_bytes=len(module))
        assert tc.install(Example, wasm=wasm, remote=host) is None

        assert host.request("PUT", "/lib", body=bytearray(module),
                            headers=[("Content-Type", "application/wasm")]) is None

        wasm.write_bytes(module + b"x")
        with pytest.raises(RuntimeError) as error:
            tc.install(Example, wasm=wasm, remote=host)
        assert error.value.code == "payload_too_large"
        assert uploads == [module, module]


def test_http_wasm_upload_aborts_if_the_open_file_is_truncated(tmp_path):
    wasm = tmp_path / "module.wasm"
    size = 16 * 1024 * 1024
    with wasm.open("wb") as file:
        file.truncate(size)

    received = []
    closed = threading.Event()

    def respond(handler):
        with wasm.open("r+b") as file:
            file.truncate(0)
        handler.connection.settimeout(3)
        received.append(len(handler.rfile.read(int(handler.headers["Content-Length"]))))
        handler.close_connection = True
        closed.set()

    with serve(respond) as endpoint:
        host = tc.Host(endpoint, max_materialization_bytes=size)
        with pytest.raises(RuntimeError) as error:
            host.request("PUT", "/lib", body=wasm, headers=[("content-type", "application/wasm")])
        assert error.value.code == "bad_request"
        assert closed.wait(3)

    assert received[0] < size


def test_http_projection_exhaustion_is_a_quota_error():
    values = [None] * 16
    with serve(body_response(json.dumps(values).encode())) as endpoint:
        host = tc.Host(endpoint, max_materialization_bytes=512)
        with pytest.raises(RuntimeError) as error:
            host.request("GET", "/result")
        assert error.value.code == "payload_too_large"
        assert tc.Host(endpoint, max_materialization_bytes=16384).request("GET", "/result") == values

    schema = [["key", str(tc.URI(tc.Tuple[tc.Value]))]]
    tree = {str(tc.URI(tc.BTree)): [schema, [[None] * 128, []]]}
    prefix = json.dumps(tree).encode()[:-3]
    closed = threading.Event()
    with serve(unfinished_response(prefix, closed)) as endpoint:
        result = tc.Host(endpoint, max_materialization_bytes=2048).request("GET", "/tree")
        rows = iter(result)
        with pytest.raises(RuntimeError) as error:
            next(rows)
        assert error.value.code == "payload_too_large"
        assert next(rows, None) is None
        assert closed.wait(2)


@pytest.mark.parametrize(
    ("finish", "sparse"),
    [("drop", False), ("drop", True), ("close", False), ("expire", False), ("expire", True)],
)
def test_collection_iterator_owns_unfinished_body(finish, sparse):
    closed = threading.Event()
    if sparse:
        path = str(tc.URI(tc.Tensor))
        schema = [str(tc.URI(tc.U64)), [3]]
        prefix = b"{" + json.dumps(path).encode() + b":[" + json.dumps(schema).encode() + b",[[[0],4],"
        first_row = (0,)
    else:
        path = str(tc.URI(tc.Table))
        schema = [[[["id", str(tc.URI(tc.U64))]], []], []]
        prefix = b"{" + json.dumps(path).encode() + b":[" + json.dumps(schema).encode() + b",[[1],"
        first_row = [1]

    with serve(unfinished_response(prefix, closed)) as endpoint:
        timeout = 0.5 if finish == "expire" else 3
        result = tc.Host(endpoint, timeout=timeout).request("GET", "/result")
        assert isinstance(result, tc.Tensor if sparse else tc.Table)
        assert result.schema == schema
        items = result.keys if sparse else result.values
        if finish == "expire":
            rows = items()
            assert closed.wait(2)
            assert result.schema == schema
            with pytest.raises(RuntimeError) as error:
                next(rows)
            assert error.value.code == "temporarily_unavailable"
            assert next(rows, None) is None
        elif finish == "close":
            rows = items()
            assert next(rows) == first_row
            rows.close()
            assert next(rows, None) is None
        else:
            for row in items():
                assert row == first_row
                break
            else:
                pytest.fail("expected a row before the HTTP body finished")

        assert closed.wait(2)
        assert result.schema == schema
        assert next(items(), None) is None


@pytest.mark.parametrize(("literal", "schema", "contents"), [
    (tc.Tensor.dense("u64", [2], [4, 9]), [str(tc.URI(tc.U64)), [2]], [4, 9]),
    (tc.Tensor.dense("u64", [], [7]), [str(tc.URI(tc.U64)), []], [7]),
    (tc.Tensor.sparse("u64", [2]), [str(tc.URI(tc.U64)), [2]], []),
    (tc.Tensor.sparse("f64", [3], [([2], 9)]), [str(tc.URI(tc.state.F64)), [3]], [[[2], 9]]),
    (tc.Tensor.dense("c32", [1], [3 + 4j]), [str(tc.URI(tc.state.C64)), [1]], [[3, 4]]),
    (tc.Tensor.sparse("c64", [3], [([2], 3 + 4j)]), [str(tc.URI(tc.state.C128)), [3]], [[[2], [3, 4]]]),
])
def test_http_tensor_uses_the_shared_row_codec(literal, schema, contents):
    payload = {str(tc.URI(tc.Tensor)): [schema, contents]}
    with serve(echo_request_body) as endpoint:
        uploaded = tc.Host(endpoint).request("POST", "/tensor", body=literal)
        assert json.loads(bytes.fromhex(uploaded)) == payload

    with serve(body_response(json.dumps(payload).encode())) as endpoint:
        host = tc.Host(endpoint)
        result = host.request("GET", "/tensor")
        assert isinstance(result, tc.Tensor)
        assert (result.dtype, result.shape, result.layout) == (literal.dtype, literal.shape, literal.layout)
        assert result.type_spec == literal.type_spec
        assert (result.ndim, result.size) == (literal.ndim, literal.size)
        number = lambda value: complex(*value) if isinstance(value, list) else value
        expected = ([(coord, number(value)) for coord, value in contents]
                    if literal.layout == "sparse" else [number(value) for value in contents])
        assert list(result.iter_elements()) == expected

        def check_invalid_iteration(tensor):
            if not tensor.shape:
                with pytest.raises(TypeError):
                    iter(tensor)
            elif tensor.layout == "dense":
                with pytest.raises(TypeError):
                    tensor.items()

        check_invalid_iteration(result)
        assert list(result.iter_elements()) == []

        result = host.request("GET", "/tensor")
        check_invalid_iteration(result)
        if result.shape:
            assert list(result) == ([tuple(coord) for coord, _ in contents]
                                    if literal.layout == "sparse" else expected)
        else:
            assert list(result.iter_elements()) == contents
        assert result.schema == literal.schema == schema

        result = host.request("GET", "/tensor")
        result._form.close()
        check_invalid_iteration(result)
        assert list(result if result.shape else result.iter_elements()) == []


def test_http_deadline_includes_collection_construction(monkeypatch):
    constructed = threading.Event()
    from_form = tc.Tensor._from_form

    def slow_constructor(form):
        result = from_form(form)
        constructed.set()
        threading.Event().wait(0.3)
        return result

    monkeypatch.setattr(tc.Tensor, "_from_form", staticmethod(slow_constructor))
    payload = {str(tc.URI(tc.Tensor)): [[str(tc.URI(tc.U64)), [1]], [1]]}
    with serve(body_response(json.dumps(payload).encode())) as endpoint:
        with pytest.raises(RuntimeError) as error:
            tc.Host(endpoint, timeout=0.2).request("GET", "/tensor")
        assert constructed.is_set()
        assert error.value.code == "temporarily_unavailable"


def test_http_collection_iteration_uses_logical_keys_and_blocks():
    columns = [
        ["id", str(tc.URI(tc.U64))],
        ["group", str(tc.URI(tc.String))],
    ]
    schema = [[columns, [["value", str(tc.URI(tc.U64))]]], [["by_value", "value"]]]
    table = {str(tc.URI(tc.Table)): [schema, [[7, "a", 8], [7, "b", 9]]]}
    tensor_schema = [str(tc.URI(tc.U64)), [3, 4], 0]

    for entries, expected in (
        ([[[0, 1], 8], [[2, 3], 9]], [((0,), [0, 8, 0, 0]), ((2,), [0, 0, 0, 9])]),
        ([], []),
    ):
        payload = {str(tc.URI(tc.Tensor)): [tensor_schema, entries]}
        with serve(body_response(json.dumps(payload).encode())) as endpoint:
            result = tc.Host(endpoint).request("GET", "/tensor")
            assert result.schema[-1] == result.sparse_axis == 0
            assert [(key, list(block)) for key, block in result.items()] == expected

    with serve(body_response(json.dumps(table).encode())) as endpoint:
        result = tc.Host(endpoint).request("GET", "/table")
        assert result.schema == schema
        assert list(result.items()) == [((7, "a"), [7, "a", 8]), ((7, "b"), [7, "b", 9])]
        assert list(result.items()) == []


@pytest.mark.parametrize(
    "invalid",
    ["column", "index", "index_column", "reserved_index", "index_path", "arity", "dtype", "overflow"],
)
def test_http_table_rejects_malformed_schema_or_rows(invalid):
    dtype = "not a value type" if invalid == "column" else str(tc.URI(tc.U64))
    indices = {
        "index": [["missing_columns"]],
        "index_column": [["index", ["missing"]]],
        "reserved_index": [["primary", ["value"]]],
        "index_path": [["nested/index", ["value"]]],
    }
    value_dtype = str(tc.URI(tc.Number, "uint", "8"))
    schema = [[[["id", dtype]], [["value", value_dtype]]], indices.get(invalid, [])]
    row = {"dtype": [3, "not a number"], "overflow": [3, 256]}.get(invalid, [3])
    payload = {str(tc.URI(tc.Table)): [schema, [[1, 2], row]]}
    with serve(body_response(json.dumps(payload).encode())) as endpoint:
        host = tc.Host(endpoint)
        if invalid == "column" or invalid in indices:
            with pytest.raises(RuntimeError) as error:
                host.request("GET", "/table")
        else:
            rows = iter(host.request("GET", "/table").items())
            assert next(rows) == ((1,), [1, 2])
            with pytest.raises(RuntimeError) as error:
                next(rows)
            assert next(rows, None) is None
        assert error.value.code == "bad_gateway"


def test_http_btree_validates_row_arity_and_preserves_tuple_keys():
    dtype = str(tc.URI(tc.U64))
    path = str(tc.URI(tc.BTree))
    payload = {path: [[["a", dtype], ["b", dtype]], [[1, 2], [3]]]}
    with serve(body_response(json.dumps(payload).encode())) as endpoint:
        rows = iter(tc.Host(endpoint).request("GET", "/tree"))
        assert next(rows) == [1, 2]
        with pytest.raises(RuntimeError) as error:
            next(rows)
        assert error.value.code == "bad_gateway"
        assert next(rows, None) is None

    payload = {path: [[["key", str(tc.URI(tc.Tuple[tc.Value]))]], [[1, 2]]]}
    with serve(body_response(json.dumps(payload).encode())) as endpoint:
        assert list(tc.Host(endpoint).request("GET", "/tree")) == [[1, 2]]


def test_http_tensor_iteration_admits_each_slice_before_allocation():
    schema = [str(tc.URI(tc.U64)), [1, 1024]]
    payload = json.dumps({str(tc.URI(tc.Tensor)): [schema, [1] * 1024]}).encode()
    with serve(body_response(payload)) as endpoint:
        host = tc.Host(endpoint, max_materialization_bytes=1024)
        result = host.request("GET", "/tensor")
        with pytest.raises(RuntimeError) as error:
            next(iter(result))
        assert error.value.code == "payload_too_large"
        assert list(host.request("GET", "/tensor").iter_elements()) == [1] * 1024


@pytest.mark.parametrize(("padding", "end", "error_code"), [
    (0, b', "extra": true}', "bad_gateway"),
    (511, b"}", None),
    (512, b"}", "payload_too_large"),
])
def test_http_response_checks_the_final_collection_delimiter(padding, end, error_code):
    payload = {str(tc.URI(tc.Tensor)): [[str(tc.URI(tc.U64)), [1]], [2]]}
    # Split padding across the Tensor payload close and its enclosing State tag.
    body = json.dumps(payload).encode()[:-2] + b" " * padding + b"]" + b" " * padding + end
    with serve(body_response(body)) as endpoint:
        result = tc.Host(endpoint, max_materialization_bytes=1024).request("GET", "/tensor")
        rows = result.iter_elements()
        assert next(rows) == 2
        if error_code:
            with pytest.raises(RuntimeError) as error:
                next(rows)
            assert error.value.code == error_code
        else:
            assert next(rows, None) is None


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("extra", [0, 1])
def test_http_collection_bound_applies_per_row(split, extra):
    limit = 1024
    tree = str(tc.URI(tc.BTree))
    schema = [["key", str(tc.URI(tc.String))]]
    prefix = b"{" + json.dumps(tree).encode() + b":[" + json.dumps(schema).encode() + b",["
    escaped = b"\\u0078" * 160
    padding = limit + extra - len(escaped) - len(b'"",')
    row = b'"' + escaped + b"x" * padding + b'",'
    body = prefix + row + b'"tail"]]}'
    release = threading.Event()

    def respond(handler):
        cut = len(prefix) + 14
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body[:cut])
        handler.wfile.flush()
        if release.wait(2):
            handler.wfile.write(body[cut:])

    with serve(respond if split else body_response(body)) as endpoint:
        try:
            result = tc.Host(endpoint, max_materialization_bytes=limit).request("GET", "/tree")
        finally:
            release.set()

        rows = iter(result)
        if extra:
            with pytest.raises(RuntimeError, match="exceeds the 1024-byte bound") as error:
                next(rows)
            assert error.value.code == "payload_too_large"
        else:
            assert list(rows) == ["x" * (160 + padding), "tail"]


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("extra", [0, 1])
def test_http_tensor_probe_counts_against_first_row(sparse, first, split, extra):
    limit = 1024
    count = 2 if first else 3
    schema = [str(tc.URI(tc.U64)), [3]] if sparse else [str(tc.URI(tc.state.C128)), [count]]
    header = b"{" + json.dumps(str(tc.URI(tc.Tensor))).encode() + b":[" + json.dumps(schema).encode() + b",["
    initial = b"" if first else (b"[[0],1]," if sparse else b"[1,2],")
    start = b"[[1]," if sparse else b"[3,"
    end = b"4],"
    row = start + b" " * (limit + extra - len(start) - len(end)) + end
    body = header + initial + row + (b"[[2],5]" if sparse else b"[5,6]") + b"]]}"
    release = threading.Event()

    def respond(handler):
        cut = len(header) + len(initial) + len(start) + 2
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body[:cut])
        handler.wfile.flush()
        if release.wait(2):
            handler.wfile.write(body[cut:])

    with serve(respond if split else body_response(body)) as endpoint:
        try:
            result = tc.Host(endpoint, max_materialization_bytes=limit).request("GET", "/tensor")
        finally:
            release.set()

        rows = result.iter_elements()
        if not first:
            assert next(rows) == (([0], 1) if sparse else 1 + 2j)
        if extra:
            with pytest.raises(RuntimeError) as error:
                next(rows)
            assert error.value.code == "payload_too_large"
        else:
            assert list(rows) == ([([1], 4), ([2], 5)] if sparse else [3 + 4j, 5 + 6j])


@pytest.mark.parametrize(("body", "message"), [
    (b'{"id":1,"id":2}', "duplicate state map member"),
    (b'{"item":{"/state/collection/table":[', "nested HTTP collections"),
    (b'{"/state/object/instance":[', "HTTP Class instances cannot be projected into Python"),
    (b'[1,', "invalid HTTP response"),
    (b'true false', "unexpected trailing data"),
    (json.dumps("x" * 5000).encode(), "exceeds the 4096-byte bound"),
])
def test_http_rejects_invalid_or_oversized_results(body, message):
    with serve(body_response(body)) as endpoint:
        with pytest.raises(RuntimeError, match=message):
            tc.Host(endpoint, max_materialization_bytes=4096).request("GET", "/result")


def test_http_projects_structured_values_and_empty_responses():
    definition = {str(tc.URI(tc.state.OpDef, "post")): [["result", 1]]}
    identity = "/class/example-devco/example/0.1.0"
    parent = str(tc.URI(tc.Map))
    payload = {
        "route": definition,
        "items": {str(tc.URI(tc.Tuple[tc.Value])): [1, 2]},
        "class": {"/state/object/class": [identity, {parent: {"read": definition}}]},
    }
    with serve(body_response(json.dumps(payload).encode())) as endpoint:
        result = tc.execute(tc.opref.get(endpoint + "/state/opdef"))
        assert result["items"] == [1, 2]
        assert inspect_ir(result["route"]) == ("POST", (), [("result", 1)])
        declared = result["class"][identity]
        assert declared["parent"] == parent
        assert inspect_ir(declared["prototype"]["read"]) == inspect_ir(result["route"])

    with serve(body_response(b"", status=201)) as endpoint:
        assert tc.Host(endpoint).request("GET", "/result") is None

    with serve(body_response(b"null")) as endpoint:
        assert tc.Host(endpoint).request("GET", "/result") is None

    for status, body in [(200, b""), (202, b"42"), (206, b"42")]:
        with serve(body_response(body, status=status)) as endpoint:
            with pytest.raises(RuntimeError) as error:
                tc.Host(endpoint).request("GET", "/result")
            assert error.value.code == "bad_gateway"

    with serve(body_response(b"42", content_type="application/tbon")) as endpoint:
        with pytest.raises(RuntimeError) as error:
            tc.Host(endpoint).request("GET", "/result")
        assert error.value.code == "bad_gateway"


def test_http_authorization_is_unambiguous_and_stays_on_its_origin():
    def respond(handler):
        value = handler.headers.get_all("authorization", [])
        body_response(json.dumps(value).encode())(handler)

    with serve(respond) as endpoint:
        url = endpoint + "/result"
        token = SimpleNamespace(bearer_token="default")
        host = tc.Host(endpoint, token=token)
        with pytest.raises(ValueError, match="transaction controls"):
            host._transport.request("GET", url + "?Txn%5fId=caller-owned", [], None, False)
        assert host.request("GET", url) == ["Bearer default"]
        assert host.request("GET", url, headers=[("Authorization", "Bearer explicit")]) == ["Bearer explicit"]
        with pytest.raises(RuntimeError) as duplicate:
            host.request("GET", url, headers=[
                ("Authorization", "Bearer first"), ("AUTHORIZATION", "Bearer last"),
            ])
        assert duplicate.value.code == "bad_request"

        def delayed():
            threading.Event().wait(0.05)
            yield "x-extra", "1"
            raise AssertionError("requested another header after timeout")

        with pytest.raises(RuntimeError) as expired:
            tc.Host(endpoint, timeout=0.01).request("GET", url, headers=delayed())
        assert expired.value.code == "temporarily_unavailable"

        class SlowHeaders:
            def __iter__(self):
                threading.Event().wait(0.05)
                return self

            def __next__(self):
                raise AssertionError("pulled a header after iterator acquisition timed out")

        with pytest.raises(RuntimeError) as expired:
            tc.Host(endpoint, timeout=0.01)._transport.request("GET", url, SlowHeaders(), None, False)
        assert expired.value.code == "temporarily_unavailable"

        def excessive():
            for _ in range(101):
                yield "x-extra", "1"
            raise AssertionError("read past the first excess header")

        with pytest.raises(ValueError):
            tc.opref.get(url, headers=excessive())

        # Authorization, Accept and Host also count toward the wire limit.
        for headers in (
            excessive(),
            [("x-extra", "1")] * 98,
            [("Content-Length", "1")],
            [("HoSt", "other.invalid")],
        ):
            with pytest.raises(RuntimeError) as invalid:
                host.request("GET", url, headers=headers)
            assert invalid.value.code == "bad_request"

        assert tc.Host("https://example.com", token=token).request("GET", url) == []
        with tc.backend(token=token, headers=[("AuThOrIzAtIoN", "Bearer ambient")]):
            assert tc.execute(tc.opref.get(url)) == []
            assert tc.execute(tc.opref.get(url, headers=[("Authorization", "Bearer explicit")])) == [
                "Bearer explicit",
            ]
        with tc.backend(remote=host):
            assert tc.execute(tc.opref.get(url)) == ["Bearer default"]


@pytest.mark.parametrize(
    "status, body, code",
    [
        (400, b'{"bad_request":{"message":"upload rejected","stack":[]}}', "bad_request"),
        (200, b"null", "bad_gateway"),
    ],
)
def test_http_upload_stops_at_an_early_response(status, body, code):
    responded = threading.Event()
    release = threading.Event()

    def respond(handler):
        try:
            assert handler.headers["Transfer-Encoding"] == "chunked"
            size = int(handler.rfile.readline(), 16)
            assert size > 0
            assert len(handler.rfile.read(size + 2)) == size + 2
            body_response(body, status=status)(handler)
            responded.set()
            release.wait(2)
        finally:
            handler.close_connection = True

    # The unsupported tail can only be reached after encoding more than a
    # connection's write window. The peer responds after the first chunk.
    upload = {"data": ["x" * (256 * 1024)] * 64 + [object()]}
    with serve(respond) as endpoint:
        try:
            with pytest.raises(RuntimeError) as error:
                tc.Host(endpoint).request("POST", "/upload", body=upload)
            assert error.value.code == code
            assert responded.wait(1)
        finally:
            release.set()


def echo_request_body(handler):
    if handler.headers.get("Transfer-Encoding") == "chunked":
        chunks = []
        while line := handler.rfile.readline():
            size = int(line, 16)
            if not size:
                break
            chunks.append(handler.rfile.read(size))
            assert handler.rfile.read(2) == b"\r\n"
        else:
            return
        assert handler.rfile.readline() == b"\r\n"
        body = b"".join(chunks)
    else:
        body = handler.rfile.read(int(handler.headers.get("Content-Length", "0")))
    body_response(json.dumps(body.hex()).encode())(handler)


def test_http_definition_uploads_preserve_the_wire_format():
    from .test_class_authoring import NamedPoint, Point
    from .test_service import Example

    fixtures = Path(__file__).with_name("fixtures")
    definitions = [
        ("/class", Point.definition()),
        ("/class", NamedPoint.definition()),
        ("/service", compile_ir(Example)),
    ]
    expected = [
        *json.loads((fixtures / "class_definitions.json").read_text()),
        json.loads((fixtures / "service.json").read_text()),
    ]
    with serve(echo_request_body) as endpoint:
        host = tc.Host(endpoint)
        for (root, definition), wire in zip(definitions, expected, strict=True):
            body = host.request("PUT", root, body=definition)
            assert json.loads(bytes.fromhex(body)) == wire


def test_http_lowering_rejects_cycles_and_exhausted_admission():
    cycle = []
    cycle.append(cycle)
    left = tc.state.Scalar()
    right = tc.state.Scalar(left)
    left._form = right

    with serve(echo_request_body) as endpoint:
        host = tc.Host(endpoint, max_materialization_bytes=4096)
        for value in (cycle, left):
            with pytest.raises(ValueError, match="nesting limit"):
                host.request("POST", "/upload", body=value)
        with pytest.raises(RuntimeError) as error:
            host.request("POST", "/upload", body=tc.String("x" * 4096))
        assert error.value.code == "payload_too_large"


def test_http_upload_preserves_absent_null_and_raw_bodies():
    failed_row = ValueError("could not lower the next row")
    received = []

    def respond(handler):
        received.append((handler.headers.get("Accept"), handler.headers.get("Content-Type")))
        echo_request_body(handler)

    class BrokenRow(tc.String):
        def _lower(self, scope):
            raise failed_row

    with serve(respond) as endpoint:
        host = tc.Host(endpoint)
        assert host.request("POST", "/upload") == ""
        assert host.request("POST", "/upload", body=tc.Null()) == b"null".hex()
        assert received == [("application/json", None), ("application/json", "application/json")]

        text = "https://example.com/demo"
        raw = b"\x00asm"
        encoded = host.request("POST", "/upload", body={"text": text, "link": tc.Link(text)})
        uploaded = json.loads(bytes.fromhex(encoded))
        assert uploaded == {"text": {str(tc.URI(tc.String)): text}, "link": text}
        arguments = {"value": tc.Tuple[tc.Value]([1, 2]), "scalar": tc.Tuple([1, 2])}
        encoded = host.request("POST", "/upload", body=arguments)
        assert json.loads(bytes.fromhex(encoded)) == {
            "value": {str(tc.URI(tc.Tuple[tc.Value])): [1, 2]},
            "scalar": [1, 2],
        }
        with pytest.raises(ValueError):
            host.request("POST", "/upload", body=tc.Tuple[tc.Value]([{"key": 1}]))
        encoded = host.request("POST", "/upload", body=raw)
        assert json.loads(bytes.fromhex(encoded)) == {str(tc.URI(tc.Bytes)): "AGFzbQ=="}
        assert host.request("PUT", "/lib", body=raw, headers=[
            ("Content-Type", "Application/Wasm; version=1"), ("Accept", "*/*"),
        ]) == raw.hex()
        assert received[-1] == ("*/*", "Application/Wasm; version=1")
        before = len(received)
        with pytest.raises(RuntimeError) as error:
            host.request("PUT", "/lib", body=b"", headers=[("Content-Type", "application/wasm")])
        assert error.value.code == "bad_request"
        assert len(received) == before

        for accept in ("application/tbon", "application/json;q=0, */*", "application/tbon, application/json;q=0.5"):
            with pytest.raises(RuntimeError) as error:
                host.request("POST", "/upload", body=BrokenRow("unused"), headers=[("Accept", accept)])
            assert error.value.code == "bad_request"
        assert len(received) == before
        assert host.request("POST", "/upload", headers=[("Accept", "application/*")]) == ""
        for media in ("application/tbon", "application/wasm"):
            with pytest.raises(RuntimeError) as error:
                host.request("POST", "/upload", body=raw, headers=[("Content-Type", media)])
            assert error.value.code == "bad_request"
        with pytest.raises(ValueError):
            host.request("POST", "/upload", body={"bad/key": 1})
        with pytest.raises(TypeError, match="cannot lower form object"):
            host.request("POST", "/upload", body={"data": object()})

        columns = [("key", tc.URI(tc.String))]
        encoded = host.request("POST", "/upload", body=tc.BTree(columns, ["first"]))
        assert json.loads(bytes.fromhex(encoded)) == {
            str(tc.URI(tc.BTree)): [[["key", str(tc.URI(tc.String))]], ["first"]],
        }
        with pytest.raises(ValueError) as error:
            host.request("POST", "/upload", body=tc.BTree(columns, ["first", BrokenRow("second")]))
        assert error.value is failed_row


@pytest.mark.parametrize(("status", "code"), [
    (200, "temporarily_unavailable"),
    (302, "bad_gateway"),
])
def test_stalled_http_body_obeys_deadline_and_is_not_read_on_redirect(status, code):
    release = threading.Event()

    def respond(handler):
        handler.send_response(status)
        if status == 302:
            handler.send_header("Location", "/another-request")
        handler.send_header("Content-Length", "4")
        handler.end_headers()
        release.wait(2)

    with serve(respond) as endpoint:
        try:
            with pytest.raises(RuntimeError) as error:
                tc.Host(endpoint, timeout=0.1).request("GET", "/result")
            assert error.value.code == code
        finally:
            release.set()
