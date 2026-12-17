//! Normalize Python State composition and delegate native collection construction.

use futures::TryStreamExt;
use pyo3::prelude::*;
use tc_collection::{Collection, StorageContext};
use tc_error::TCError;
use tc_state::State;

use crate::native::{
    Budget, Error,
    input::{self, Node},
};

pub(super) fn input_error(error: Error) -> PyErr {
    match error {
        Error::Budget => super::tc_error(super::body_too_large()),
        Error::Message(message) => super::tc_error(TCError::bad_request(message)),
        Error::Python(error) => error,
    }
}

pub(super) async fn into_state<Txn: StorageContext>(
    raw: Py<PyAny>,
    txn: &Txn,
    budget: &Budget,
    remaining: usize,
) -> PyResult<State<Txn>> {
    budget
        .charge(size_of::<State<Txn>>())
        .map_err(input_error)?;

    let node =
        Python::attach(|py| input::node(raw.bind(py), budget, remaining)).map_err(input_error)?;

    Ok(match node {
        Node::Scalar(value) => State::from(value),
        // Keep Tensor dtype dispatch out of the recursive authoring frame.
        Node::Tensor(tensor) => {
            let tensor = Box::pin(tensor.into_tensor(txn))
                .await
                .map_err(super::tc_error)?;

            State::Collection(tensor.into())
        }
        Node::Map(mut children) => {
            let mut map = tc_ir::Map::new();
            while let Some(key) = children.pop_front() {
                let entry = Python::attach(|py| input::map_entry(&mut map, key.bind(py), budget))
                    .map_err(input_error)?;

                let value = children.pop_front().expect("snapshotted map entry");
                let value = Box::pin(into_state(value, txn, budget, remaining - 1)).await?;
                entry.insert(value);
            }

            State::from(map)
        }
        Node::Tuple(children) => {
            let mut values = Vec::with_capacity(children.len());
            for value in children {
                values.push(Box::pin(into_state(value, txn, budget, remaining - 1)).await?);
            }

            State::from(values)
        }
        Node::Rows(rows) => {
            let class = rows.class;
            let (schema, rows) = rows.into_parts(budget.clone());
            let mut failure = None;
            let rows = rows.map_err(|error| match error {
                Error::Budget => super::body_too_large(),
                Error::Python(error) => {
                    failure = Some(error);
                    TCError::bad_request("row conversion failed")
                }
                Error::Message(message) => TCError::bad_request(message),
            });

            Box::pin(Collection::from_rows(txn, class, schema, rows))
                .await
                .map(State::from)
                .map_err(|error| failure.unwrap_or_else(|| super::tc_error(error)))?
        }
    })
}
