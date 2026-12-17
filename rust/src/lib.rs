#![deny(unsafe_code)]
// PyO3 emits unsafe operations only inside generated module glue.
#![allow(unsafe_op_in_unsafe_fn)]

use pyo3::prelude::*;
#[cfg(feature = "local-host")]
pub(crate) use tinychain::*;

#[cfg(feature = "http-client")]
mod http;
mod native;
#[cfg(feature = "http-client")]
mod rows;
#[cfg(feature = "local-host")]
mod runtime;
#[cfg(feature = "http-client")]
mod wasm;

#[cfg(feature = "http-client")]
#[pyfunction(name = "_check_request_target")]
fn check_request_target(target: &str) -> PyResult<()> {
    if !matches!(tinychain::uri::split_path_and_txn_id(target), Ok((_, None))) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Python client does not expose transaction controls",
        ));
    }

    Ok(())
}

#[cfg(feature = "http-client")]
enum RequestBody {
    State(Py<PyAny>),
    Bytes(Py<PyAny>, usize),
    File(tokio::fs::File, usize),
}

#[cfg(feature = "http-client")]
impl RequestBody {
    fn exact(&self) -> Option<usize> {
        match self {
            Self::State(_) => None,
            Self::Bytes(_, len) | Self::File(_, len) => Some(*len),
        }
    }
}

#[cfg(feature = "http-client")]
async fn request_body(
    headers: &hyper::HeaderMap,
    installation: Option<pathlink::Label>,
    body: Option<Py<PyAny>>,
) -> PyResult<Option<RequestBody>> {
    use tinychain::http::{ContentType, Format};

    let Some(body) = body else {
        return Ok(None);
    };

    match ContentType::from_headers(headers) {
        Some(ContentType::State(Format::Json)) => Ok(Some(RequestBody::State(body))),
        Some(content @ ContentType::Wasm) => {
            content.for_request(installation).map_err(tc_error)?;
            wasm::source(body).await.map(Some)
        }
        _ => Err(bad_request("unsupported request content type")),
    }
}

#[cfg(feature = "http-client")]
fn request_metadata<'a>(
    method: &str,
    target: &str,
    headers: &'a mut hyper::HeaderMap,
    fields: Option<&Bound<'_, PyAny>>,
    deadline: tinychain::Deadline,
) -> PyResult<(tinychain::Method, Option<&'a str>)> {
    use hyper::header::{CONTENT_LENGTH, HOST, HeaderName, HeaderValue, TRANSFER_ENCODING};

    deadline.check().map_err(tc_error)?;
    check_request_target(target)?;
    let method = method
        .parse()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    if let Some(fields) = fields {
        let mut fields = fields.try_iter()?.enumerate();
        loop {
            // Both __iter__ and __next__ can run arbitrary Python code.
            deadline.check().map_err(tc_error)?;
            let field = fields.next();
            deadline.check().map_err(tc_error)?;
            let Some((index, field)) = field else { break };
            if index >= tinychain::http_client::HttpClient::MAX_HEADERS {
                return Err(bad_request("too many request headers"));
            }

            let field = field?;
            let (name, value) = field.extract::<(&str, &str)>()?;
            let name = name.parse::<HeaderName>().map_err(bad_request)?;
            if name == HOST || name == CONTENT_LENGTH || name == TRANSFER_ENCODING {
                return Err(bad_request(
                    "request authority and framing are supplied by the transport",
                ));
            }

            let value = value.parse::<HeaderValue>().map_err(bad_request)?;
            headers.try_append(name, value).map_err(bad_request)?;
        }
    }

    let bearer = tinychain::http::parse_bearer_token(headers).map_err(tc_error)?;
    Ok((method, bearer))
}

#[cfg(feature = "http-client")]
fn bad_request(error: impl std::fmt::Display) -> PyErr {
    tc_error(tc_error::TCError::bad_request(error))
}

#[pymodule]
fn tinychain_local(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    if !cfg!(panic = "abort") {
        return Err(pyo3::exceptions::PyImportError::new_err(
            "tinychain_local requires panic=abort; rebuild with the application profile",
        ));
    }

    native::register(module)?;
    module.add("_MAX_SCALAR_DEPTH", tc_ir::MAX_SCALAR_DEPTH)?;
    module.add("_MAX_VALUE_DEPTH", tc_value::MAX_VALUE_DEPTH)?;
    #[cfg(feature = "http-client")]
    {
        http::register(module)?;
        module.add_class::<rows::CollectionRows>()?;
        module.add_function(wrap_pyfunction!(check_request_target, module)?)?;
        module.add(
            "_MAX_REQUEST_HEADERS",
            tinychain::http_client::HttpClient::MAX_HEADERS,
        )?;
    }

    #[cfg(feature = "local-host")]
    runtime::register_python_api(module)?;

    Ok(())
}

fn tc_error(err: tc_error::TCError) -> PyErr {
    let exception = pyo3::exceptions::PyRuntimeError::new_err(err.message().to_string());
    Python::attach(|py| {
        let value = exception.value(py);
        let _ = value.setattr("code", err.code().to_string());
        if let Some(pressure) = err.pressure() {
            let _ = value.setattr("reason", pressure.reason().to_string());
            let _ = value.setattr("resource", pressure.resource());
            let _ = value.setattr("retry_after_ms", pressure.retry_after_ms());
            let _ = value.setattr("reliability", pressure.reliability().to_string());
        }
    });

    exception
}

#[cfg(feature = "http-client")]
struct Runtime(Option<tokio::runtime::Runtime>);

#[cfg(feature = "http-client")]
impl Runtime {
    fn new(runtime: tokio::runtime::Runtime) -> Self {
        Self(Some(runtime))
    }

    fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        self.0.as_ref().expect("owned runtime").block_on(future)
    }
}

#[cfg(feature = "http-client")]
impl Drop for Runtime {
    fn drop(&mut self) {
        // Python can collect an independent adapter while polling a request.
        if tokio::runtime::Handle::try_current().is_ok() {
            self.0.take().expect("owned runtime").shutdown_background();
        }
    }
}

#[cfg(feature = "http-client")]
fn io_runtime() -> std::io::Result<std::sync::Arc<Runtime>> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .map(Runtime::new)
        .map(std::sync::Arc::new)
}
