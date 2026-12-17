use std::sync::Arc;

use futures::stream::BoxStream;
use pyo3::prelude::*;
use tc_collection::{
    CollectionType, CollectionView, TensorItem, TensorItems, collection::CollectionSchema,
};
use tc_error::{TCError, TCResult};
use tc_state::StateView;
use tinychain::kernel::{NativeResponse, ResponseNode};

use crate::{
    native::{Budget, DEFAULT_LIMIT, Error, project},
    rows::CollectionRows,
};

#[pyclass(name = "StateHandle")]
pub struct PyStateHandle {
    response: NativeResponse,
    runtime: Arc<crate::Runtime>,
}

impl PyStateHandle {
    pub(super) fn new(response: NativeResponse, runtime: Arc<crate::Runtime>) -> Self {
        Self { response, runtime }
    }

    fn tensor_cursor(
        &self,
        select: impl FnOnce(&ResponseNode<'_>) -> TCResult<()>,
        stream: impl FnOnce(TensorItems) -> TCResult<BoxStream<'static, TCResult<TensorItem>>>
        + Send
        + 'static,
    ) -> PyResult<CollectionRows> {
        self.response
            .inspect(select)
            .map_err(project::iteration_error)?;

        let read = self.response.stream(move |view, deadline| {
            let StateView::Collection(CollectionView::Tensor(view)) = view else {
                unreachable!("the retained result has a Tensor schema");
            };

            stream(view.into_elements(move || deadline.check()))
        });

        let (deadline, items) =
            super::wait(&self.runtime, read)?.map_err(project::iteration_error)?;

        Ok(CollectionRows::from_tensor(
            items,
            Arc::clone(&self.runtime),
            deadline,
            DEFAULT_LIMIT,
        ))
    }

    fn project(
        &self,
        py: Python<'_>,
        node: ResponseNode<'_>,
        budget: &Budget,
        typed: bool,
    ) -> PyResult<Py<PyAny>> {
        budget.admit_state()?;
        let child = |node| self.project(py, node, budget, typed);
        if let Some(scalar) = node.scalar() {
            return project::response_scalar(py, scalar, budget, typed);
        }

        if let Some(class) = node.class() {
            return project::response_class(py, class, budget);
        }

        let node = match node.into_elements() {
            Ok(items) => {
                let form = project::sequence(py, items, child)?;
                return project::response_tuple(py, form, typed);
            }
            Err(node) => node,
        };

        let node = match node.into_entries() {
            Ok(entries) => {
                let form = project::mapping(py, entries, budget, child)?;
                return project::response_map(py, form, typed);
            }
            Err(node) => node,
        };

        if let Some(class) = node.collection_class() {
            let response = node.retain().map_err(super::tc_error)?;
            return project::collection(py, class, Self::new(response, Arc::clone(&self.runtime)));
        }

        Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "embedded projection of a Class instance is unsupported",
        ))
    }
}

#[pymethods]
impl PyStateHandle {
    #[pyo3(signature = (typed = false))]
    pub fn value(&self, typed: bool) -> PyResult<Py<PyAny>> {
        super::wait(
            &self.runtime,
            self.response.project(|node| {
                Python::attach(|py| {
                    self.project(py, node, &Budget::new(DEFAULT_LIMIT), typed)
                        .map_err(|error| {
                            let error = Error::from(error);
                            let Some(failure) = error.projection_failure() else {
                                return Box::new((
                                    TCError::conflict("response projection failed"),
                                    error.into(),
                                ));
                            };

                            let error = super::tc_error(failure.clone());
                            Box::new((failure, error))
                        })
                })
            }),
        )?
        .map_err(super::tc_error)?
    }

    #[getter]
    fn schema(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.response
            .inspect(|node| {
                let result = match node.collection_schema()? {
                    Some(schema) => {
                        let (_, schema) = <(pathlink::PathBuf, tc_value::Value)>::from(schema);
                        project::materialized_value(py, &schema, &Budget::new(DEFAULT_LIMIT))
                            .map_err(project::response_error)
                    }
                    None => Err(pyo3::exceptions::PyAttributeError::new_err(
                        "expected a collection result",
                    )),
                };

                Ok(result)
            })
            .map_err(super::tc_error)?
    }

    fn tensor_info(&self) -> PyResult<(String, Vec<u64>, Option<usize>)> {
        self.response
            .inspect(|node| {
                Ok(match node.collection_schema()? {
                    Some(CollectionSchema::Tensor(schema)) => Ok(project::tensor_info(
                        schema.dtype(),
                        schema.shape(),
                        schema.sparse_axis(),
                    )),
                    _ => Err(pyo3::exceptions::PyTypeError::new_err(
                        "expected native Tensor",
                    )),
                })
            })
            .map_err(super::tc_error)?
    }

    fn tensor_elements(&self) -> PyResult<CollectionRows> {
        self.tensor_cursor(
            |node| match node.collection_class() {
                Some(CollectionType::Tensor(_)) => Ok(()),
                _ => Err(TCError::bad_request("expected a Tensor result")),
            },
            |items| Ok(items.into_elements()),
        )
    }

    #[pyo3(signature = (keys_only=None))]
    fn tensor_items(&self, keys_only: Option<bool>) -> PyResult<CollectionRows> {
        self.tensor_cursor(
            |node| {
                let Some(CollectionSchema::Tensor(schema)) = node.collection_schema()? else {
                    return Err(TCError::bad_request("expected a Tensor result"));
                };

                TensorItems::validate_iteration(schema.shape(), schema.sparse_axis(), keys_only)
            },
            move |items| {
                items
                    .into_items(keys_only, DEFAULT_LIMIT)
                    .map_err(|failure| failure.0)
            },
        )
    }

    fn rows(&self) -> PyResult<CollectionRows> {
        let key_width = self
            .response
            .inspect(|node| match node.collection_schema()? {
                Some(CollectionSchema::BTree(_)) => Ok(None),
                Some(CollectionSchema::Table(schema)) => Ok(Some(schema.key().len())),
                _ => Err(TCError::bad_request("expected a BTree or Table result")),
            })
            .map_err(super::tc_error)?;

        let read = self.response.stream(|view, _| match view {
            StateView::Collection(CollectionView::BTree(view)) => Ok(view.into_parts().1),
            StateView::Collection(CollectionView::Table(view)) => Ok(view.into_parts().1),
            _ => unreachable!("the retained result has a row schema"),
        });

        let (deadline, rows) = super::wait(&self.runtime, read)?.map_err(super::tc_error)?;

        Ok(CollectionRows::from_native_rows(
            rows,
            key_width,
            Arc::clone(&self.runtime),
            deadline,
            DEFAULT_LIMIT,
        ))
    }
}
