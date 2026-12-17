use std::{path::PathBuf, sync::Arc};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use pathlink::Link;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyModule, PyString},
};
use tinychain::wasm_installation;

use super::{authoring, types::PyStateHandle};
use crate::{
    Kernel, KernelOptions, RequestBody,
    native::{Budget, input},
};

fn trusted_actor(token: &Bound<'_, PyAny>) -> PyResult<(Link, crate::auth::Actor)> {
    use std::str::FromStr;

    let host = Link::from_str(&token.getattr("host")?.extract::<String>()?)
        .map_err(|_| PyValueError::new_err("invalid token host"))?;
    let actor_id = token.getattr("actor_id")?.extract::<String>()?;
    let algorithm = token.getattr("alg")?.extract::<String>()?;
    let algorithm = algorithm
        .parse::<rjwt::AlgKind>()
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let public_key = STANDARD
        .decode(
            token
                .getattr("public_key_b64")?
                .extract::<String>()?
                .as_bytes(),
        )
        .map_err(|_| PyValueError::new_err("invalid public key base64"))?;
    let secret_key = token
        .getattr("secret_key_b64")
        .ok()
        .and_then(|value| value.extract::<String>().ok())
        .filter(|value| !value.trim().is_empty());
    let actor = if let Some(secret_key) = secret_key {
        let key = STANDARD
            .decode(secret_key.as_bytes())
            .map_err(|_| PyValueError::new_err("invalid secret key base64"))?;
        let key = rjwt::SigningKey::from_bytes(algorithm, &key)
            .map_err(|_| PyValueError::new_err("invalid secret key"))?;
        crate::auth::Actor::with_signing_key(actor_id, key)
    } else {
        let key = crate::auth::verifying_key_from_bytes(algorithm, &public_key)
            .map_err(|_| PyValueError::new_err("invalid public key"))?;
        crate::auth::Actor::with_verifying_key(actor_id, key)
    };

    token
        .getattr("bearer_token")?
        .cast::<PyString>()?
        .to_str()?;

    Ok((host, actor))
}

#[pyclass(name = "KernelHandle", from_py_object)]
#[derive(Clone)]
pub struct KernelHandle {
    inner: Arc<Kernel>,
    runtime: Arc<crate::Runtime>,
}

impl KernelHandle {
    fn from_kernel(kernel: Kernel, runtime: Arc<crate::Runtime>) -> Self {
        Self {
            inner: Arc::new(kernel),
            runtime,
        }
    }

    fn wait<F>(&self, fut: F) -> PyResult<F::Output>
    where
        F: std::future::Future + Send,
        F::Output: Send,
    {
        super::wait(&self.runtime, fut)
    }
}

#[pymethods]
impl KernelHandle {
    /// Construct a local kernel using native application handlers.
    /// Call shutdown before releasing its runtime or reopening its storage.
    #[staticmethod]
    #[pyo3(signature = (data_dir=None, workspace=None, token=None, request_ttl_secs=None, max_request_bytes_unauth=None))]
    pub fn local(
        data_dir: Option<PathBuf>,
        workspace: Option<PathBuf>,
        token: Option<&Bound<'_, PyAny>>,
        request_ttl_secs: Option<u64>,
        max_request_bytes_unauth: Option<usize>,
    ) -> PyResult<Self> {
        let data_dir = data_dir.ok_or_else(|| PyValueError::new_err("data_dir is required"))?;
        let workspace = workspace.ok_or_else(|| PyValueError::new_err("workspace is required"))?;
        let host_id = "tc-py-host".parse().expect("valid embedded host identity");
        let mut limits = crate::HostLimits::default();
        if let Some(secs) = request_ttl_secs.filter(|value| *value > 0) {
            limits.transaction_ttl = std::time::Duration::from_secs(secs);
        }

        if let Some(max_bytes) = max_request_bytes_unauth.filter(|value| *value > 0) {
            limits.ingress.request_body_bytes = max_bytes;
        }

        let keyring = crate::auth::KeyringActorResolver::default();
        if let Some((host, actor)) = token.map(trusted_actor).transpose()? {
            keyring.insert(host, actor).map_err(super::tc_error)?;
        }

        let runtime = crate::io_runtime()
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;

        let kernel = super::wait(
            &runtime,
            Kernel::open(
                KernelOptions {
                    data_dir: &data_dir,
                    workspace: &workspace,
                    host_id: &host_id,
                    limits,
                    actors: keyring,
                    gateway: Arc::new(crate::HttpGateway),
                    local_origins: Vec::new(),
                    psk_keys: &[],
                    bootstrap_required: false,
                },
                None,
            ),
        )?
        .map_err(super::tc_error)?;

        Ok(Self::from_kernel(kernel, runtime))
    }

    /// Return the native result handle, or None when the operation has no result.
    #[pyo3(signature = (method, path, *, body=None, headers=None))]
    pub fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<Py<PyAny>>,
        headers: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<PyStateHandle>> {
        let deadline = self.inner.deadline();
        let mut normalized = hyper::HeaderMap::new();
        let (method, bearer) =
            crate::request_metadata(method, path, &mut normalized, headers, deadline)?;

        let bearer = bearer.map(str::to_owned);

        let response = self.wait(async {
            Box::pin(self.inner.request(
                deadline,
                method,
                path,
                bearer,
                async move |installation: Option<pathlink::Label>| {
                    let input = crate::request_body(&normalized, installation, body).await?;
                    Ok(input.map(|body| {
                        let exact = body.exact();
                        (body, exact)
                    }))
                },
                async move |input, txn, limit, installation: Option<pathlink::Label>| {
                    let body = match input {
                        RequestBody::State(body) => body,
                        RequestBody::Bytes(value, len) => {
                            let bytes =
                                Python::attach(|py| crate::wasm::module(value.bind(py), len))?;

                            return wasm_installation(bytes).map_err(super::tc_error);
                        }
                        RequestBody::File(file, len) => {
                            let bytes = crate::wasm::read(file, len).await?;
                            return wasm_installation(bytes).map_err(super::tc_error);
                        }
                    };

                    let budget = Budget::new(limit);
                    if installation.is_none() {
                        return Box::pin(authoring::into_state(
                            body,
                            txn,
                            &budget,
                            tc_ir::MAX_SCALAR_DEPTH,
                        ))
                        .await;
                    }

                    let definition = Python::attach(|py| input::definition(body.bind(py), &budget))
                        .map_err(authoring::input_error)?;

                    definition.into_state(limit).map_err(super::tc_error)
                },
            ))
            .await
            .map_err(super::tc_error)?
        })??;

        Ok(response.map(|response| PyStateHandle::new(response, Arc::clone(&self.runtime))))
    }

    /// Revoke idle results and iterators, drain active work, and join finalization.
    pub fn shutdown(&self) -> PyResult<()> {
        self.wait(self.inner.shutdown())
    }

    pub fn __enter__(kernel: PyRef<'_, Self>) -> PyRef<'_, Self> {
        kernel
    }

    pub fn __exit__(
        &self,
        _exception_type: &Bound<'_, PyAny>,
        _exception: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.shutdown()
    }

    pub fn healthz(&self) -> PyResult<()> {
        self.inner.health().map(|_| ()).map_err(super::tc_error)
    }
}

pub fn register_python_api(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<KernelHandle>()?;
    module.add_class::<PyStateHandle>()
}
