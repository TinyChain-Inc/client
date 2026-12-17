from __future__ import annotations

from types import SimpleNamespace

import pytest

import tinychain_local
import tinychain as tc

from .support import inspect_ir


class Greeter(tc.Library):
    publisher = "example-devco"
    resource_name = "greeter"
    version = "0.1.0"

    @tc.get
    def hello(self, name: str) -> tc.String:
        return tc.String("Hello, {{name}}!").render(name=name)


class AuthContextLibrary(tc.Library):
    publisher = "example-devco"
    resource_name = "auth-context"
    version = "0.1.0"

    @tc.get
    def context(self) -> tc.Ref:
        return tc.auth.context()


@pytest.fixture
def remote_calls(monkeypatch):
    calls = []

    class Transport:
        def __init__(self, _limit, _timeout):
            pass

        def request(self, method, url, headers, body, _typed):
            calls.append((method, url, body, dict(headers)))

    monkeypatch.setattr(tinychain_local, "HttpTransport", Transport)
    return calls


def test_host_carries_default_auth_and_builds_route_url(remote_calls):
    token = tc.auth.SignedBearerToken(
        host="https://tokens.example",
        actor_id="demo",
        alg="falcon512",
        public_key_b64="pub",
        bearer_token="token-123",
    )
    host = tc.Host("https://testnet.example", token=token)
    greeter = Greeter()

    assert (
        host.url(greeter, "hello")
        == "https://testnet.example/lib/example-devco/greeter/0.1.0/hello"
    )

    host.request("GET", tc.URI(greeter, "hello"))
    assert remote_calls == [
        (
            "GET",
            "https://testnet.example/lib/example-devco/greeter/0.1.0/hello",
            None,
            {"authorization": "Bearer token-123"},
        )
    ]


def test_install_python_library_to_remote_uses_canonical_payload_and_auth(remote_calls):
    token = tc.auth.SignedBearerToken(
        host="https://tokens.example",
        actor_id="demo",
        alg="falcon512",
        public_key_b64="pub",
        bearer_token="token-123",
    )
    host = tc.Host("https://testnet.example", token=token)

    assert tc.install(Greeter, remote=host) is None
    [(method, url, data, headers)] = remote_calls
    assert (method, url) == ("PUT", "https://testnet.example/lib")
    assert headers["authorization"] == "Bearer token-123"
    payload = data
    assert list(payload) == ["/lib/example-devco/greeter/0.1.0"]
    assert list(payload["/lib/example-devco/greeter/0.1.0"]) == ["hello"]
    assert isinstance(payload[Greeter.class_id().path]["hello"], tc.state.GetOpDef)
    assert "schema" not in payload
    assert "artifacts" not in payload


def test_remote_install_lowers_runtime_request_to_canonical_ir(remote_calls, monkeypatch):
    host = tc.Host("https://testnet.example", token=SimpleNamespace(bearer_token="default-token"), timeout=1.0)

    def new_transport(*args):
        pytest.fail("installation created a second HTTP transport")

    monkeypatch.setattr(tinychain_local, "HttpTransport", new_transport)
    token = SimpleNamespace(bearer_token="token-123")
    assert tc.install(AuthContextLibrary, remote=host, token=token) is None

    _, _, data, headers = remote_calls[0]
    assert headers["authorization"] == "Bearer token-123"
    payload = data
    route = payload[AuthContextLibrary.class_id().path]["context"]
    assert inspect_ir(route) == ("GET", ("key",), [("result", ("GET", "/host/auth/context", None))])


def test_string_value_render_is_the_only_value_render_surface():
    rendered = tc.String("Hello, {{name}}!").render(name="Ada")
    assert isinstance(rendered, tc.String)
    assert tc.state.form_of(rendered) == "Hello, Ada!"
    assert tc.state.form_of(tc.String("{{a}} {{b}}").render(a="{{b}}", b="Ada")) == "{{b}} Ada"
    template = tc.String("{% if show %}{{name}}{% else %}hidden{% endif %}")
    assert tc.state.form_of(template.render(show=False, name="Ada")) == "hidden"
    assert hasattr(tc.String("plain"), "render")
    assert not hasattr(tc.Number(1), "render")


def test_host_rejects_client_transaction_controls(remote_calls):
    host = tc.Host("https://testnet.example")
    greeter = Greeter()

    with pytest.raises(TypeError):
        host.url(greeter, "hello", txn_id="caller-owned")

    for target in (
        "/lib?txn_id=caller-owned",
        "https://testnet.example/lib?TXN_ID=caller-owned",
        "/lib?other=1&%74xn_id=caller-owned",
    ):
        with pytest.raises(ValueError, match="transaction controls"):
            host.request("POST", target)
    assert remote_calls == []

    literal = tc.URI("state", "literal?txn_id=caller-owned")
    assert host.request("POST", literal) is None
    [(method, url, _, _)] = remote_calls
    assert (method, url) == ("POST", host.link(literal).absolute())
    assert "%3F" in url
