//! Stream HTTP uploads from Python authoring forms.

use std::{collections::VecDeque, sync::Mutex};

use bytes::Bytes;
use destream::en::{self, IntoStream};
use futures::{Stream, StreamExt, TryStreamExt, future::Either};
use pyo3::prelude::*;
use tc_ir::Id;
use tc_value::class::NativeClass;

use crate::native::{Budget, Error, input};

struct Object<'a> {
    raw: Py<PyAny>,
    budget: Budget,
    error: &'a Mutex<Option<Error>>,
}

impl<'en> IntoStream<'en> for Object<'en> {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        let events = Events {
            current: Some(self.raw),
            frames: Vec::new(),
            budget: self.budget,
            error: self.error,
        };

        let errors = self.error;
        encoder.encode_events(futures::stream::iter(events.map(move |event| {
            event.map_err(|error| en::Error::custom(record_error(error, errors)))
        })))
    }
}

/// Encode a foreign object with one budget for retained nodes and output bytes.
pub(crate) fn json(
    raw: Py<PyAny>,
    installation: Option<pathlink::Label>,
    budget: Budget,
    errors: &Mutex<Option<Error>>,
) -> Result<impl Stream<Item = Result<Bytes, Error>> + '_, Error> {
    let error = |error: destream_json::en::Error| {
        errors
            .lock()
            .expect("Python encoder error lock poisoned")
            .take()
            .unwrap_or_else(|| Error::Message(error.to_string()))
    };

    let stream = if installation.is_some() {
        let definition = Python::attach(|py| input::definition(raw.bind(py), &budget))?;
        destream_json::encode(definition).map(Either::Left)
    } else {
        destream_json::encode(Object {
            raw,
            budget: budget.clone(),
            error: errors,
        })
        .map(Either::Right)
    }
    .map_err(error)?;

    Ok(stream.map(move |chunk| {
        let chunk = chunk.map_err(error)?;
        budget.charge(chunk.len())?;
        Ok(chunk)
    }))
}

fn record_error(error: Error, slot: &Mutex<Option<Error>>) -> String {
    let message = error.to_string();
    *slot.lock().expect("Python encoder error lock poisoned") = Some(error);
    message
}

enum Leaf<'a> {
    Key(Id),
    Scalar(tc_ir::Scalar),
    Tensor(tc_collection::DenseBlock),
    Rows(input::Rows, Budget, &'a Mutex<Option<Error>>),
}

impl<'en> IntoStream<'en> for Leaf<'en> {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        match self {
            Self::Key(key) => key.into_stream(encoder),
            Self::Scalar(scalar) => scalar.into_stream(encoder),
            Self::Tensor(tensor) => tensor.into_stream(encoder),
            Self::Rows(rows, budget, errors) => {
                encoder.collect_map([(rows.class.path(), Rows(rows, budget, errors))])
            }
        }
    }
}

struct Rows<'a>(input::Rows, Budget, &'a Mutex<Option<Error>>);

impl<'en> IntoStream<'en> for Rows<'en> {
    fn into_stream<E: en::Encoder<'en>>(self, encoder: E) -> Result<E::Ok, E::Error> {
        let Self(rows, budget, errors) = self;
        let class = rows.class;
        let (schema, rows) = rows.into_parts(budget);
        class.encode_rows(
            schema,
            rows.map_err(move |error| tc_error::TCError::bad_request(record_error(error, errors))),
            encoder,
        )
    }
}

struct Events<'a> {
    current: Option<Py<PyAny>>,
    frames: Vec<(bool, VecDeque<Py<PyAny>>)>,
    budget: Budget,
    error: &'a Mutex<Option<Error>>,
}

impl<'a> Iterator for Events<'a> {
    type Item = Result<en::Event<Leaf<'a>>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let (raw, key) = match self.current.take() {
            Some(value) => (value, false),
            None => {
                let (map, children) = self.frames.last_mut()?;
                // Each map entry contributes two slots, starting with its key.
                let key = *map && children.len() % 2 == 0;
                match children.pop_front() {
                    Some(value) => (value, key),
                    None => {
                        self.frames.pop();
                        return Some(Ok(en::Event::End));
                    }
                }
            }
        };

        Some(Python::attach(|py| {
            let value = raw.bind(py);
            if key {
                return Ok(en::Event::Value(Leaf::Key(input::map_key(
                    value,
                    &self.budget,
                )?)));
            }

            let remaining = tc_ir::MAX_SCALAR_DEPTH - self.frames.len();
            Ok(match input::node(value, &self.budget, remaining)? {
                input::Node::Map(children) => {
                    let len = children.len() / 2;
                    self.frames.push((true, children));
                    en::Event::MapStart(Some(len))
                }
                input::Node::Tuple(children) => {
                    let len = children.len();
                    self.frames.push((false, children));
                    en::Event::SeqStart(Some(len))
                }
                input::Node::Scalar(scalar) => en::Event::Value(Leaf::Scalar(scalar)),
                input::Node::Tensor(tensor) => en::Event::Value(Leaf::Tensor(tensor)),
                input::Node::Rows(rows) => {
                    en::Event::Value(Leaf::Rows(rows, self.budget.clone(), self.error))
                }
            })
        }))
    }
}
