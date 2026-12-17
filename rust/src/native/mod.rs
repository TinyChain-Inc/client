//! Project Python authoring forms and native values at the client boundary.

use std::{
    collections::VecDeque,
    fmt,
    sync::{Arc, Mutex},
};

use pyo3::{
    prelude::*,
    types::{PyDict, PyList, PyString, PyTuple},
};

mod handle;
pub(crate) mod input;
pub(crate) mod project;

pub(crate) use handle::DenseBlock;

/// Snapshot a Python container's references before detached or asynchronous work.
pub(crate) fn children(
    raw: &Bound<'_, PyAny>,
    map: bool,
    charge: impl FnOnce(usize) -> Result<(), Error>,
) -> Result<VecDeque<Py<PyAny>>, Error> {
    use destream::de::Error as _;

    let slots = if map {
        raw.cast::<PyDict>()?
            .len()
            .checked_mul(2)
            .ok_or_else(|| Error::custom("container size overflow"))?
    } else if let Ok(list) = raw.cast::<PyList>() {
        list.len()
    } else {
        raw.cast::<PyTuple>()?.len()
    };

    charge(
        slots
            .checked_mul(std::mem::size_of::<Py<PyAny>>())
            .ok_or_else(|| Error::custom("container size overflow"))?,
    )?;

    let mut children = VecDeque::with_capacity(slots);
    if map {
        for (key, value) in raw.cast::<PyDict>()?.iter() {
            if !key.is_instance_of::<PyString>() {
                return Err(Error::custom("map keys must be strings"));
            }

            children.push_back(key.unbind());
            children.push_back(value.unbind());
        }
    } else if let Ok(list) = raw.cast::<PyList>() {
        children.extend(list.iter().map(Bound::unbind));
    } else {
        children.extend(raw.cast::<PyTuple>()?.iter().map(Bound::unbind));
    }

    Ok(children)
}

#[cfg(feature = "http-client")]
pub(crate) fn wait<F>(runtime: &crate::Runtime, future: F) -> PyResult<F::Output>
where
    F: std::future::Future + Send,
    F::Output: Send,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "synchronous Python calls cannot run inside an active Tokio runtime",
        ));
    }

    Python::attach(|py| py.detach(|| Ok(runtime.block_on(future))))
}

pub(crate) const DEFAULT_LIMIT: usize = 64 * 1024 * 1024;

#[derive(Debug)]
pub(crate) enum Error {
    Message(String),
    Python(PyErr),
    Budget,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Message(message) => f.write_str(message),
            Self::Python(error) => error.fmt(f),
            Self::Budget => f.write_str("Python materialization exceeds byte budget"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::convert::Infallible> for Error {
    fn from(value: std::convert::Infallible) -> Self {
        match value {}
    }
}

impl destream::de::Error for Error {
    fn custom<T: fmt::Display>(value: T) -> Self {
        Self::Message(value.to_string())
    }
}

impl From<PyErr> for Error {
    fn from(value: PyErr) -> Self {
        if Python::attach(|py| value.is_instance_of::<BudgetExceeded>(py)) {
            Self::Budget
        } else {
            Self::Python(value)
        }
    }
}

impl From<pyo3::CastError<'_, '_>> for Error {
    fn from(value: pyo3::CastError<'_, '_>) -> Self {
        Self::Message(value.to_string())
    }
}

impl From<Error> for PyErr {
    fn from(value: Error) -> Self {
        match value {
            Error::Message(message) => pyo3::exceptions::PyValueError::new_err(message),
            Error::Python(error) => error,
            Error::Budget => BudgetExceeded::new_err(value.to_string()),
        }
    }
}

pyo3::create_exception!(
    tinychain_local,
    BudgetExceeded,
    pyo3::exceptions::PyValueError
);

// Independently retained child streams share one finite materialization budget.
#[derive(Clone)]
pub(crate) struct Budget(Arc<Mutex<usize>>);

impl Budget {
    pub(crate) fn new(limit: usize) -> Self {
        Self(Arc::new(Mutex::new(limit)))
    }

    pub(crate) fn charge(&self, bytes: usize) -> Result<(), Error> {
        let mut remaining = self.0.lock().expect("codec budget poisoned");
        *remaining = remaining.checked_sub(bytes).ok_or(Error::Budget)?;

        Ok(())
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    handle::register(module)
}
