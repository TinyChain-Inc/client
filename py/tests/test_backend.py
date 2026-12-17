import pathlib

import pytest

import tinychain as tc
import tinychain._local as tc_local

from .support import install_token


def test_backend_healthz_routes_to_rust_handler(tmp_path: pathlib.Path):
    backend = tc_local.kernel_handle().local(
        data_dir=tmp_path / "data",
        workspace=tmp_path / "workspace",
    )
    try:
        # Should return without running the python stubs because the Rust health handler responds
        backend.healthz()
    finally:
        backend.shutdown()


def test_backend_validates_request_bodies(tmp_path: pathlib.Path):
    backend = tc_local.kernel_handle().local(
        data_dir=tmp_path / "data",
        workspace=tmp_path / "workspace",
    )
    try:
        for path, media in (
            ("/lib", "text/plain"),
            ("/state", "application/tbon"),
            ("/state", "application/wasm"),
            ("/class", "application/wasm"),
            ("/service", "application/wasm"),
        ):
            with pytest.raises(RuntimeError) as error:
                backend.request("PUT", path, headers=[("content-type", media)], body={})
            assert error.value.code == "bad_request"

        with pytest.raises(ValueError):
            backend.request("POST", "/state", body={"bad/key": 1})

        failure = ValueError("row could not be lowered")

        class BrokenRow(tc.String):
            def _lower(self, scope):
                raise failure

        with pytest.raises(ValueError) as error:
            backend.request("POST", "/state", body=tc.BTree([("key", tc.URI(tc.String))], [BrokenRow("x")]))
        assert error.value is failure

        with tc.backend(backend), pytest.raises(RuntimeError) as absent:
            tc.execute(tc.opref.delete("/state/unknown"))
        with pytest.raises(RuntimeError) as null:
            backend.request("DELETE", "/state/unknown", body=tc.Null())
        assert absent.value.code == "bad_request"
        assert null.value.code == "not_found"
    finally:
        backend.shutdown()


def test_kernel_handle_installs_library_via_rust_handlers(tmp_path: pathlib.Path):
    class Hello(tc.Library):
        publisher = "example-devco"
        resource_name = "hello"
        version = "0.1.0"

    class Updated(tc.Library):
        publisher = "example-devco"
        resource_name = "updated"
        version = "0.2.0"

        @tc.get
        def hello(self):
            return "hello"

    token = install_token(Hello.class_id().path, Updated.class_id().path)
    kernel = tc.kernel.with_library(
        Hello(),
        data_dir=tmp_path,
        token=token,
    )
    try:
        response = kernel.request("GET", Hello.class_id().path)
        assert response.value() == {}

        with pytest.raises(RuntimeError) as malformed:
            kernel.request("GET", Hello.class_id().path, headers=[("authorization", "Basic bad")])
        assert malformed.value.code == "unauthorized"

        with pytest.raises(RuntimeError) as duplicate:
            kernel.request("GET", Hello.class_id().path, headers=[
                ("Authorization", "Bearer invalid"),
                ("authorization", f"Bearer {token.bearer_token}"),
            ])
        assert duplicate.value.code == "bad_request"

        for field in (("Transfer-Encoding", "chunked"), ("Host", "other.invalid")):
            with pytest.raises(RuntimeError) as framing:
                kernel.request("GET", Hello.class_id().path, headers=[field])
            assert framing.value.code == "bad_request"

        with pytest.raises(RuntimeError) as absolute:
            kernel.request("GET", "https://other.example" + Hello.class_id().path)
        assert absolute.value.code == "bad_request"

        headers = iter([
            ("authorization", "Bearer invalid"),
            ("AUTHORIZATION", f"Bearer {token.bearer_token}"),
        ])
        with tc.backend(kernel, headers=headers, token=token) as backend:
            for _ in range(2):
                with pytest.raises(RuntimeError) as duplicate:
                    tc.execute(tc.auth.context())
                assert duplicate.value.code == "bad_request"

            override = [("Authorization", f"Bearer {token.bearer_token}")]
            context = backend.dispatch("GET", "/host/auth/context", headers=override).value()
            assert context["principal"].endswith(f"::{token.actor_id}")

        put_response = tc.install(Updated, kernel=kernel, token=token)
        assert put_response is None

        response_after = kernel.request("GET", Updated.class_id().path)
        assert "hello" in response_after.value()
    finally:
        kernel.shutdown()


def test_kernel_handle_rejects_unauthorized_library_install(tmp_path: pathlib.Path):
    class Hello(tc.Library):
        publisher = "example-devco"
        resource_name = "hello"
        version = "0.1.0"

    class Updated(tc.Library):
        publisher = "example-devco"
        resource_name = "updated"
        version = "0.2.0"

        @tc.get
        def hello(self):
            return "hello"

    kernel = tc.kernel.with_library(
        Hello(), data_dir=tmp_path, token=install_token(Hello.class_id().path)
    )
    try:
        with pytest.raises(ValueError, match="token"):
            tc.install(Updated, kernel=kernel, token=None)
    finally:
        kernel.shutdown()


def test_local_body_limits_and_canonical_definition_errors(tmp_path):
    with tc_local.kernel_handle().local(
        data_dir=tmp_path / "data", workspace=tmp_path / "workspace",
        max_request_bytes_unauth=4,
    ) as kernel:
        with pytest.raises(ValueError, match="transaction controls"):
            kernel.request("GET", "/state?Txn%5fId=caller-owned")

        for body in ("1234", b"1234"):
            with pytest.raises(RuntimeError) as error:
                kernel.request("GET", "/state", body=body)
            assert error.value.code == "payload_too_large"

        for root in ("/lib", "/class", "/service"):
            for body in ({}, ["/lib/example/item/1.0.0", {}], "{"):
                with pytest.raises(RuntimeError) as error:
                    kernel.request(
                        "PUT", root, body=body,
                        headers=[("Content-Type", "Application/Json; charset=utf-8")],
                    )
                assert error.value.code == "bad_request"

        # Application lowering must exhaust the class budget before reaching the tail.
        body = {"/class/example/item/1.0.0": {"prototype": ["x" * 300_000] * 4 + [object()]}}
        with pytest.raises(RuntimeError) as error:
            kernel.request("PUT", "/class", body=body)
        assert error.value.code == "payload_too_large"

    kernel.shutdown()
    with pytest.raises(RuntimeError) as error:
        kernel.request("GET", "/state")
    assert error.value.code == "temporarily_unavailable"


def test_local_native_results_and_concurrent_shutdown(tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor

    class Point(tc.Class, tc.Map):
        publisher = "example-devco"
        resource_name = "point"
        version = "1.0.0"

    class Echo(tc.Library):
        publisher = "example-devco"
        resource_name = "native_handoff"
        version = "1.0.0"
        classes = (Point,)

        @tc.get
        def echo(self, key: tc.String) -> tc.String:
            return key

        @tc.get
        def hello(self) -> tc.String:
            return "hello"

        @tc.get
        def points(self, cxt):
            cxt.point = tc.state.GetOpRef(Point.class_id())
            return {"point": cxt.point}

        @tc.get
        def empty(self):
            return tc.Null()

    token = install_token(Echo.class_id().path, Point.class_id().path)
    with tc_local.kernel_handle().local(
        data_dir=tmp_path / "data", workspace=tmp_path / "workspace",
        token=token, request_ttl_secs=15, max_request_bytes_unauth=65 << 20,
    ) as kernel:
        tc.install(Echo, kernel=kernel, token=token)
        point = kernel.request("GET", Point.class_id().path)
        alias = point
        points = kernel.request("GET", str(tc.URI(Echo.class_id(), "points")))
        for handle in (point, alias, points):
            with pytest.raises(RuntimeError) as error:
                handle.value()
            assert error.value.code == "not_implemented"

        empty = kernel.request("GET", str(tc.URI(Echo.class_id(), "empty")))
        assert empty is not None
        assert empty.value() is None

        value = kernel.request("GET", Echo.class_id().path + "/hello")
        alias = value
        assert value.value() == "hello"
        del value
        echo = str(tc.URI(Echo.class_id(), "echo"))
        with pytest.raises(TypeError):
            kernel.request("GET", echo, body=alias)
        assert kernel.request("GET", echo, body=alias.value()).value() == "hello"

        text = "https://example.com/demo"
        for argument, expected in ((text, tc.String), (tc.Link(text), tc.Link), (b"data", tc.Bytes)):
            echoed = kernel.request("GET", echo, body=argument)
            assert isinstance(echoed.value(True), expected)

        key = tc.Tuple[tc.Value]([1, [2, "nested"]])
        echoed = kernel.request("GET", echo, body=key).value(True)
        assert tc.uri(echoed[1]) == tc.uri(key)
        assert kernel.request("GET", echo, body=echoed).value() == [1, [2, "nested"]]

        oversized = kernel.request("GET", echo, body=b"x" * (64 << 20))
        with pytest.raises(RuntimeError) as error:
            oversized.value()
        assert error.value.code == "payload_too_large"
        assert error.value.reason == "quota_exceeded"
        del oversized

        expired = kernel.request("GET", Echo.class_id().path + "/hello")
        # Deliberately exhaust the host's three-second request deadline; this
        # waits for expiry, rather than coordinating concurrent operations.
        time.sleep(3.2)
        with pytest.raises(RuntimeError) as error:
            expired.value()
        assert error.value.code == "temporarily_unavailable"
        assert alias.value() == "hello"  # Completed results remain reusable.

        # Idle results can outlive shutdown without holding request capacity.
        abandoned = kernel.request("GET", Echo.class_id().path + "/hello")
        with ThreadPoolExecutor(max_workers=2) as workers:
            list(workers.map(lambda _: kernel.shutdown(), range(2)))
        with pytest.raises(RuntimeError) as error:
            abandoned.value()
        assert error.value.code == "temporarily_unavailable"
    kernel.shutdown()


def test_expiry_stops_result_projection_and_iteration(tmp_path):
    import time

    class Echo(tc.Library):
        publisher = "example-devco"
        resource_name = "native_expiry"
        version = "1.0.0"

        @tc.get
        def echo(self, key: tc.Number) -> tc.Number:
            return key

        @tc.post
        def tensor(self, value: tc.Tensor) -> tc.Tensor:
            return value

    number_path = str(tc.URI(Echo.class_id(), "echo"))
    token = install_token(Echo.class_id().path)
    with tc_local.kernel_handle().local(
        data_dir=str(tmp_path / "data"), workspace=str(tmp_path / "workspace"),
        token=token, request_ttl_secs=1,
    ) as kernel:
        tc.install(Echo, kernel=kernel, token=token)
        # Native scalar handles have the same lifetime contract as collection handles.
        source = kernel.request("GET", number_path, body=7)
        assert source.value() == 7
        unpolled = kernel.request("GET", number_path, body=8)
        tensor = kernel.request(
            "POST", str(tc.URI(Echo.class_id(), "tensor")),
            body={"value": tc.Tensor.dense("u64", [1], [9])},
        )
        with pytest.raises(TypeError):
            tensor.tensor_items(keys_only=True)
        assert list(tensor.tensor_elements()) == [9]
        rows = tensor.tensor_elements()
        # Deliberately cross fixed TTL plus inbound clock-skew allowance. This is
        # an expiry test, not synchronization between concurrent operations.
        time.sleep(4.2)
        for handle in (source, unpolled):
            with pytest.raises(RuntimeError) as error:
                handle.value()
            assert error.value.code == "conflict"
        with pytest.raises(RuntimeError) as error:
            tensor.tensor_items()
        assert error.value.code == "conflict"
        del tensor
        with pytest.raises(RuntimeError) as error:
            next(rows)
        assert error.value.code == "conflict"
        assert next(rows, None) is None
        del source, unpolled
