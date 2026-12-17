use std::{
    future::Future,
    sync::{Arc, Mutex},
};

use futures::{TryStreamExt, stream::BoxStream};
use pyo3::prelude::*;
use tc_collection::{TensorItem, TensorItems, TensorReader, TensorRowDecoder};
use tc_error::TCResult;
use tc_value::Value;
use tinychain::Deadline;
#[cfg(feature = "local-host")]
use tinychain::kernel::ResponseDeadline;

use crate::{
    Runtime,
    native::{Budget, project, wait},
};

// Only HTTP results retain metadata after handing off their one-shot cursor.
enum Schema {
    Rows(Py<PyAny>),
    Tensor(project::TensorInfo),
}

#[pyclass(name = "_CollectionRows")]
pub(crate) struct CollectionRows {
    cursor: Option<Cursor>,
    schema: Option<Schema>,
    key_width: Option<usize>,
}

enum Source {
    Rows(BoxStream<'static, TCResult<Value>>),
    Tensor(BoxStream<'static, TCResult<TensorItem>>),
    PendingTensor(TensorItems),
}

struct Cursor {
    source: ScopedSource,
    runtime: Arc<Runtime>,
    limit: usize,
}

enum ScopedSource {
    Http {
        deadline: Deadline,
        parked: Arc<Mutex<Option<Source>>>,
        expiry: tokio::task::JoinHandle<()>,
    },
    #[cfg(feature = "local-host")]
    Native(ResponseDeadline, Mutex<Option<Source>>),
}

impl Drop for ScopedSource {
    fn drop(&mut self) {
        match self {
            Self::Http { expiry, .. } => expiry.abort(),
            #[cfg(feature = "local-host")]
            Self::Native(..) => {}
        }
    }
}

impl ScopedSource {
    fn http(deadline: Deadline, source: Source) -> Self {
        let parked = Arc::new(Mutex::new(Some(source)));
        let weak = Arc::downgrade(&parked);
        let expiry = tokio::spawn(async move {
            tokio::time::sleep_until(deadline.instant()).await;
            if let Some(parked) = weak.upgrade() {
                let source = parked.lock().expect("collection cursor poisoned").take();
                drop(source);
            }
        });

        Self::Http {
            deadline,
            parked,
            expiry,
        }
    }

    fn check(&self) -> TCResult<()> {
        match self {
            Self::Http { deadline, .. } => deadline.check(),
            #[cfg(feature = "local-host")]
            Self::Native(deadline, _) => deadline.check(),
        }
    }

    fn deadline(&self) -> Deadline {
        match self {
            Self::Http { deadline, .. } => *deadline,
            #[cfg(feature = "local-host")]
            Self::Native(deadline, _) => Deadline::at(deadline.instant()),
        }
    }

    fn update<T>(&mut self, update: impl FnOnce(&mut Option<Source>) -> T) -> T {
        match self {
            Self::Http { parked, .. } => {
                update(&mut parked.lock().expect("collection cursor poisoned"))
            }
            #[cfg(feature = "local-host")]
            // PyO3 requires Sync. Its exclusive borrow gives direct access here.
            Self::Native(_, source) => {
                update(source.get_mut().expect("collection cursor poisoned"))
            }
        }
    }

    fn restore(&mut self, source: Option<Source>) -> TCResult<()> {
        match self {
            Self::Http {
                deadline, parked, ..
            } => {
                let mut parked = parked.lock().expect("collection cursor poisoned");
                deadline.check()?;
                *parked = source;
            }
            #[cfg(feature = "local-host")]
            Self::Native(deadline, parked) => {
                deadline.check()?;
                *parked.get_mut().expect("collection cursor poisoned") = source;
            }
        }

        Ok(())
    }
}

impl Cursor {
    fn next<T>(
        &self,
        py: Python<'_>,
        next: impl Future<Output = TCResult<Option<T>>> + Send,
        project: impl FnOnce(Python<'_>, T, &Budget) -> PyResult<Py<PyAny>>,
    ) -> PyResult<Option<Py<PyAny>>>
    where
        T: Send,
    {
        let value = wait(&self.runtime, self.source.deadline().run(next))?;
        self.source.check().map_err(crate::tc_error)?;
        let value = value.map_err(crate::tc_error)?;

        value
            .map(|item| project(py, item, &Budget::new(self.limit)))
            .transpose()
            .map_err(project::response_error)
    }
}

impl CollectionRows {
    fn new(runtime: Arc<Runtime>, limit: usize, source: ScopedSource) -> Self {
        Self {
            cursor: Some(Cursor {
                runtime,
                limit,
                source,
            }),
            schema: None,
            key_width: None,
        }
    }

    pub(crate) fn from_http_rows(
        rows: BoxStream<'static, TCResult<Value>>,
        key_width: Option<usize>,
        schema: Option<Py<PyAny>>,
        runtime: Arc<Runtime>,
        deadline: Deadline,
        limit: usize,
    ) -> Self {
        let mut cursor = Self::new(
            runtime,
            limit,
            ScopedSource::http(deadline, Source::Rows(rows)),
        );

        cursor.schema = schema.map(Schema::Rows);
        cursor.key_width = key_width;
        cursor
    }

    #[cfg(feature = "local-host")]
    pub(crate) fn from_native_rows(
        rows: BoxStream<'static, TCResult<Value>>,
        key_width: Option<usize>,
        runtime: Arc<Runtime>,
        deadline: ResponseDeadline,
        limit: usize,
    ) -> Self {
        let mut result = Self::new(
            runtime,
            limit,
            ScopedSource::Native(deadline, Mutex::new(Some(Source::Rows(rows)))),
        );

        result.key_width = key_width;
        result
    }

    #[cfg(feature = "local-host")]
    pub(crate) fn from_tensor(
        elements: BoxStream<'static, TCResult<TensorItem>>,
        runtime: Arc<Runtime>,
        deadline: ResponseDeadline,
        limit: usize,
    ) -> Self {
        Self::new(
            runtime,
            limit,
            ScopedSource::Native(deadline, Mutex::new(Some(Source::Tensor(elements)))),
        )
    }

    pub(crate) fn from_tensor_response(
        reader: TensorReader,
        decoder: impl TensorRowDecoder,
        runtime: Arc<Runtime>,
        deadline: Deadline,
        limit: usize,
    ) -> Self {
        let info = project::tensor_info(reader.dtype(), reader.shape(), reader.sparse_axis());
        let source = Source::PendingTensor(reader.into_elements(decoder));
        let mut cursor = Self::new(runtime, limit, ScopedSource::http(deadline, source));
        cursor.schema = Some(Schema::Tensor(info));
        cursor
    }
}

#[pymethods]
impl CollectionRows {
    fn rows(&mut self) -> Self {
        // The HTTP result keeps its metadata after handing off its one cursor.
        Self {
            cursor: self.cursor.take(),
            schema: None,
            key_width: self.key_width,
        }
    }

    fn tensor_elements(&mut self) -> Self {
        self.rows()
    }

    #[pyo3(signature = (keys_only=None))]
    fn tensor_items(&mut self, keys_only: Option<bool>) -> PyResult<Self> {
        let Some(Schema::Tensor((_, shape, axis))) = &self.schema else {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "expected a Tensor result",
            ));
        };

        let mut started = false;
        if let Some(cursor) = &mut self.cursor {
            let limit = cursor.limit;
            started = cursor.source.update(|source| match source.take() {
                Some(Source::PendingTensor(items)) => match items.into_items(keys_only, limit) {
                    Ok(items) => {
                        *source = Some(Source::Tensor(items));
                        Ok(true)
                    }
                    Err(failure) => {
                        let (error, items) = *failure;
                        *source = Some(Source::PendingTensor(items));
                        Err(project::iteration_error(error))
                    }
                },
                Some(active) => {
                    *source = Some(active);
                    Err(pyo3::exceptions::PyTypeError::new_err(
                        "Tensor iteration has already started",
                    ))
                }
                None => Ok(false),
            })?;
        }

        if !started {
            TensorItems::validate_iteration(shape, *axis, keys_only)
                .map_err(project::iteration_error)?;
        }

        Ok(self.rows())
    }

    fn __iter__(rows: PyRef<'_, Self>) -> PyRef<'_, Self> {
        rows
    }

    #[getter]
    fn schema(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.schema {
            Some(Schema::Rows(schema)) => Ok(schema.clone_ref(py)),
            _ => Err(pyo3::exceptions::PyAttributeError::new_err(
                "expected an HTTP row collection",
            )),
        }
    }

    fn tensor_info(&self) -> Option<project::TensorInfo> {
        match &self.schema {
            Some(Schema::Tensor(info)) => Some(info.clone()),
            _ => None,
        }
    }

    fn key_width(&self) -> Option<usize> {
        self.key_width
    }

    fn close(&mut self) {
        self.cursor.take();
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(mut cursor) = self.cursor.take() else {
            return Ok(None);
        };

        cursor.source.check().map_err(crate::tc_error)?;
        let Some(source) = cursor.source.update(Option::take) else {
            return cursor
                .source
                .check()
                .map(|()| None)
                .map_err(crate::tc_error);
        };

        let tensor = |mut items: BoxStream<'static, TCResult<TensorItem>>| -> PyResult<_> {
            let value = cursor.next(py, items.try_next(), project::tensor_item)?;
            Ok((Source::Tensor(items), value))
        };

        let (source, value) = match source {
            Source::Rows(mut rows) => {
                let value = cursor.next(py, rows.try_next(), |py, row, budget| {
                    project::materialized_value(py, &row, budget)
                })?;

                (Source::Rows(rows), value)
            }
            Source::PendingTensor(items) => tensor(items.into_elements())?,
            Source::Tensor(items) => tensor(items)?,
        };

        cursor
            .source
            .restore(value.is_some().then_some(source))
            .map_err(crate::tc_error)?;

        if value.is_some() {
            self.cursor = Some(cursor);
        }

        Ok(value)
    }
}
