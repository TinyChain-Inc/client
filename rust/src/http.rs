//! Project the shared HTTP transport into Python without retaining a wire body.

use std::{
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    task::{Context, Poll, ready},
    time::Duration,
};

use bytes::Bytes;
use destream::de::Container;
use destream_json::de::{Decoder, Error as JsonError, SourceStream};
use futures::{
    Stream, StreamExt,
    future::{BoxFuture, Either},
    stream::BoxStream,
};
use hyper::{body::HttpBody, header};
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use tc_collection::{CollectionType, RowReader, TensorHeader, TensorRowDecoder};
use tc_error::{Pressure, PressureReason, TCError, TCResult};
use tc_ir::{Id, Method, Scalar};
use tc_state::{ClassDef, StateDecoder};
use tc_value::Value;
use tinychain::{
    Deadline,
    http::{ContentType, Format},
    http_client::HttpClient,
};

use crate::{
    RequestBody, Runtime,
    native::{Budget, Error, project, wait},
    rows::CollectionRows,
};

mod wire;

const HTTP_CHUNK_BYTES: usize = 4096;
const BUDGET_EXCEEDED: usize = usize::MAX;

struct Body {
    source: hyper::Body,
    pending: Bytes,
    remaining: Arc<AtomicUsize>,
}

impl Stream for Body {
    type Item = Result<Bytes, JsonError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        use destream::de::Error as _;

        while self.pending.is_empty() {
            let chunk = ready!(Pin::new(&mut self.source).poll_data(cx));

            match chunk {
                Some(Ok(chunk)) => self.pending = chunk,
                Some(Err(error)) => return Poll::Ready(Some(Err(JsonError::custom(error)))),
                None => return Poll::Ready(None),
            }
        }

        let remaining = self.remaining.load(Ordering::Relaxed);
        let count = self.pending.len().min(HTTP_CHUNK_BYTES).min(remaining);
        if count == 0 {
            self.remaining.store(BUDGET_EXCEEDED, Ordering::Relaxed);
            return Poll::Ready(Some(Err(JsonError::custom(
                "HTTP response value exceeds the byte bound",
            ))));
        }

        self.remaining.store(remaining - count, Ordering::Relaxed);
        Poll::Ready(Some(Ok(self.pending.split_to(count))))
    }
}

type ResponseDecoder = Decoder<SourceStream<Body>>;

struct ResponseBody {
    decoder: ResponseDecoder,
    remaining: Arc<AtomicUsize>,
    limit: usize,
}

impl ResponseBody {
    fn new(source: hyper::Body, limit: usize) -> Self {
        let remaining = Arc::new(AtomicUsize::new(0));
        let decoder = Decoder::from_stream(Body {
            source,
            pending: Bytes::new(),
            remaining: Arc::clone(&remaining),
        });

        Self {
            decoder,
            remaining,
            limit,
        }
    }

    async fn read<T>(
        &mut self,
        read: impl AsyncFnOnce(&mut ResponseDecoder) -> TCResult<T>,
    ) -> TCResult<T> {
        self.read_row(0, read).await.map(|(value, _)| value)
    }

    async fn read_row<T>(
        &mut self,
        prefix: usize,
        read: impl AsyncFnOnce(&mut ResponseDecoder) -> TCResult<T>,
    ) -> TCResult<(T, usize)> {
        let buffered = self.begin_row(prefix);
        let result = read(&mut self.decoder).await;
        let consumed = self.end_row(prefix, buffered)?;
        result.map(|value| (value, consumed))
    }

    fn begin_row(&mut self, prefix: usize) -> usize {
        let buffered = self.decoder.buffered_bytes();
        // Container setup may need to see the start of the next value.
        let limit = self.limit - prefix;
        let allowance = (limit + 1).saturating_sub(buffered);
        self.remaining.store(allowance, Ordering::Relaxed);
        buffered
    }

    fn end_row(&self, prefix: usize, buffered: usize) -> TCResult<usize> {
        let limit = self.limit - prefix;
        let allowance = (limit + 1).saturating_sub(buffered);
        let remaining = self.remaining.load(Ordering::Relaxed);
        if remaining == BUDGET_EXCEEDED {
            return Err(over_budget(self.limit));
        }

        let consumed = buffered + (allowance - remaining) - self.decoder.buffered_bytes();
        if consumed > limit {
            return Err(over_budget(self.limit));
        }

        Ok(consumed)
    }

    fn rows(
        self,
        cursor: RowReader,
        tag: Container,
        deadline: Deadline,
    ) -> BoxStream<'static, TCResult<Value>> {
        futures::stream::try_unfold(
            (self, cursor, tag),
            move |(mut body, mut cursor, tag)| async move {
                deadline.check()?;
                let row = body
                    .read(async |decoder| cursor.next(decoder).await.map_err(invalid_response))
                    .await?;

                if let Some(row) = row {
                    Ok(Some((row, (body, cursor, tag))))
                } else {
                    body.read(async |decoder| {
                        let payload = cursor.finish(decoder).await;
                        finish_collection(decoder, tag, payload).await
                    })
                    .await?;

                    Ok(None)
                }
            },
        )
        .boxed()
    }
}

struct TensorBody {
    body: ResponseBody,
    tag: Container,
    deadline: Deadline,
    prefix: usize,
    buffered: usize,
}

impl TensorRowDecoder for TensorBody {
    type Decoder = ResponseDecoder;

    fn begin_row(&mut self) -> TCResult<&mut ResponseDecoder> {
        self.deadline.check()?;
        self.buffered = self.body.begin_row(self.prefix);
        Ok(&mut self.body.decoder)
    }

    fn end_row<T>(&mut self, result: Result<T, JsonError>) -> TCResult<T> {
        self.body.end_row(self.prefix, self.buffered)?;
        self.prefix = 0;
        result.map_err(invalid_response)
    }

    async fn finish(mut self, payload: Result<(), JsonError>) -> TCResult<()> {
        let result = finish_collection(&mut self.body.decoder, self.tag, payload).await;
        self.body.end_row(self.prefix, self.buffered)?;
        result
    }
}

fn invalid_response(error: impl std::fmt::Display) -> TCError {
    TCError::bad_gateway(format!("invalid HTTP response: {error}"))
}

fn projection_error(error: impl Into<Error>) -> TCError {
    let error = error.into();
    error
        .projection_failure()
        .unwrap_or_else(|| invalid_response(error))
}

fn over_budget(limit: usize) -> TCError {
    TCError::payload_too_large(
        format!("HTTP response value exceeds the {limit}-byte bound"),
        Pressure::new("/host/resource/http/body", PressureReason::QuotaExceeded),
    )
}

fn upload_too_large() -> PyErr {
    crate::tc_error(TCError::payload_too_large(
        "HTTP request body exceeds its byte bound",
        Pressure::new("/host/resource/http/body", PressureReason::QuotaExceeded),
    ))
}

#[pyclass]
struct HttpTransport {
    client: HttpClient,
    runtime: Arc<Runtime>,
    limit: usize,
    timeout: Duration,
}

#[pymethods]
impl HttpTransport {
    #[new]
    fn new(limit: usize, timeout: f64) -> PyResult<Self> {
        let timeout = Duration::try_from_secs_f64(timeout)
            .ok()
            .filter(|timeout| {
                !timeout.is_zero() && tokio::time::Instant::now().checked_add(*timeout).is_some()
            })
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("expected a positive HTTP timeout")
            })?;

        if limit == 0 || limit.checked_add(2).is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "expected a positive finite HTTP response byte bound",
            ));
        }

        Ok(Self {
            client: HttpClient::new().map_err(crate::tc_error)?,
            runtime: crate::io_runtime()?,
            limit,
            timeout,
        })
    }

    fn request(
        &self,
        method: &str,
        uri: &str,
        headers: &Bound<'_, PyAny>,
        body: Option<Py<PyAny>>,
        typed: bool,
    ) -> PyResult<Py<PyAny>> {
        let instant = tokio::time::Instant::now()
            .checked_add(self.timeout)
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("HTTP timeout exceeds the monotonic clock")
            })?;

        let deadline = Deadline::at(instant);
        let mut fields = hyper::HeaderMap::new();
        let (method, _) =
            crate::request_metadata(method, uri, &mut fields, Some(headers), deadline)?;

        if Format::negotiate(&fields) != Some(Format::Json) {
            return Err(crate::bad_request("HTTP client requires a JSON response"));
        }

        for name in [header::ACCEPT, header::CONTENT_TYPE] {
            if (name == header::ACCEPT || body.is_some()) && !fields.contains_key(&name) {
                fields
                    .try_insert(name, ContentType::State(Format::Json).into())
                    .map_err(crate::bad_request)?;
            }
        }

        let uri = uri.parse::<hyper::Uri>().map_err(crate::bad_request)?;
        let installation = if method == Method::Put && body.is_some() {
            let target = uri.path().parse().map_err(crate::bad_request)?;
            tinychain::uri::installation_root(method, &target)
        } else {
            None
        };

        let result = wait(
            &self.runtime,
            deadline.wait(async {
                let input = crate::request_body(&fields, installation, body).await?;
                if input
                    .as_ref()
                    .and_then(RequestBody::exact)
                    .is_some_and(|len| len > self.limit)
                {
                    return Err(upload_too_large());
                }

                let errors = Mutex::new(None);
                let body = match input {
                    None => None,
                    Some(RequestBody::Bytes(bytes, len)) => {
                        let bytes =
                            Python::attach(|py| crate::wasm::bytes(bytes.into_bound(py), len))?;

                        let source = futures::stream::iter([Ok(bytes)]);
                        Some((Either::Left(source), Some(len)))
                    }
                    Some(RequestBody::File(file, len)) => {
                        let chunks = crate::wasm::chunks(file, len)
                            .map(|chunk| chunk.map_err(crate::tc_error));

                        Some((Either::Right(Either::Left(chunks)), Some(len)))
                    }
                    Some(RequestBody::State(raw)) => {
                        let chunks =
                            wire::json(raw, installation, Budget::new(self.limit), &errors)
                                .map(|chunks| chunks.map(|chunk| chunk.map_err(upload_error)))
                                .map_err(upload_error)?;

                        Some((Either::Right(Either::Right(chunks)), None))
                    }
                };

                let mut request = hyper::Request::builder()
                    .uri(uri)
                    .method(method.as_str())
                    .body(body)
                    .map_err(crate::bad_request)?;

                *request.headers_mut() = fields;

                let response = self
                    .client
                    .request(request, deadline, self.limit, crate::tc_error)
                    .await?;

                if response.status() == hyper::StatusCode::NO_CONTENT {
                    return Ok(Python::attach(|py| py.None()));
                }

                if ContentType::from_headers(response.headers())
                    != Some(ContentType::State(Format::Json))
                {
                    return Err(crate::tc_error(invalid_response(
                        "unsupported response content type",
                    )));
                }

                self.response(response, deadline, typed).await
            }),
        )?
        .map_err(crate::tc_error)??;

        // A synchronous Python constructor can finish in the timer's last poll.
        deadline.check().map_err(crate::tc_error)?;
        Ok(result)
    }
}

impl HttpTransport {
    async fn response(
        &self,
        response: hyper::Response<hyper::Body>,
        deadline: Deadline,
        typed: bool,
    ) -> PyResult<Py<PyAny>> {
        let (parts, source) = response.into_parts();
        let mut body = ResponseBody::new(source, self.limit);
        let projection = Projection {
            budget: Budget::new(self.limit),
            typed,
        };

        let value = body
            .read(async |decoder| {
                if parts.status == hyper::StatusCode::CREATED
                    && decoder.is_eof().await.map_err(invalid_response)?
                {
                    return Ok(ResponseValue::Value(Python::attach(|py| py.None())));
                }

                let value =
                    tc_state::read_state(&projection, true, decoder, tc_ir::MAX_SCALAR_DEPTH)
                        .await?;

                if matches!(value, ResponseValue::Value(_)) {
                    finish(decoder).await?;
                }

                Ok(value)
            })
            .await
            .map_err(crate::tc_error)?;

        deadline.check().map_err(crate::tc_error)?;
        let (class, rows) = match value {
            ResponseValue::Value(value) => return Ok(value),
            ResponseValue::Rows {
                class,
                payload,
                tag,
            } => {
                let (schema, cursor) = *payload;
                let schema = Python::attach(|py| {
                    project::materialized_value(py, &schema, &projection.budget)
                })
                .map_err(project::response_error)?;

                let key_width = cursor.key_width();
                let rows = body.rows(cursor, tag, deadline);
                (
                    class,
                    CollectionRows::from_http_rows(
                        rows,
                        key_width,
                        Some(schema),
                        Arc::clone(&self.runtime),
                        deadline,
                        self.limit,
                    ),
                )
            }
            ResponseValue::Tensor { header, tag } => {
                let (cursor, prefix) = body
                    .read_row(0, async |decoder| {
                        (*header).resolve(decoder).await.map_err(invalid_response)
                    })
                    .await
                    .map_err(crate::tc_error)?;

                let decoder = TensorBody {
                    body,
                    tag,
                    deadline,
                    prefix,
                    buffered: 0,
                };

                (
                    tc_collection::TensorType.into(),
                    CollectionRows::from_tensor_response(
                        cursor,
                        decoder,
                        Arc::clone(&self.runtime),
                        deadline,
                        self.limit,
                    ),
                )
            }
        };

        deadline.check().map_err(crate::tc_error)?;
        Python::attach(|py| project::collection(py, class, rows))
    }
}

fn upload_error(error: Error) -> PyErr {
    match error {
        Error::Budget => upload_too_large(),
        other => PyErr::from(other),
    }
}

enum ResponseValue {
    Value(Py<PyAny>),
    Rows {
        class: CollectionType,
        payload: Box<(Value, RowReader)>,
        tag: Container,
    },
    Tensor {
        header: Box<TensorHeader>,
        tag: Container,
    },
}

impl ResponseValue {
    fn into_value(self) -> TCResult<Py<PyAny>> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Rows { .. } | Self::Tensor { .. } => Err(TCError::internal(
                "unexpected root collection in a container",
            )),
        }
    }
}

struct Projection {
    budget: Budget,
    typed: bool,
}

impl StateDecoder<ResponseDecoder> for Projection {
    type Output = ResponseValue;
    type Mapping = Py<PyDict>;
    type Sequence = Py<PyList>;
    type Error = TCError;

    fn error(error: JsonError) -> TCError {
        invalid_response(error)
    }

    fn admit(&self) -> TCResult<()> {
        self.budget.admit_state().map_err(projection_error)
    }

    fn scalar(&self, value: Scalar) -> TCResult<ResponseValue> {
        Python::attach(|py| project::response_scalar(py, &value, &self.budget, self.typed))
            .map(ResponseValue::Value)
            .map_err(projection_error)
    }

    fn class(&self, class: ClassDef) -> TCResult<ResponseValue> {
        Python::attach(|py| project::response_class(py, &class, &self.budget))
            .map(ResponseValue::Value)
            .map_err(projection_error)
    }

    fn sequence(&self) -> TCResult<Self::Sequence> {
        Ok(Python::attach(|py| PyList::empty(py).unbind()))
    }

    fn push(&self, sequence: &mut Self::Sequence, value: ResponseValue) -> TCResult<()> {
        let value = value.into_value()?;
        Python::attach(|py| sequence.bind(py).append(value)).map_err(invalid_response)
    }

    fn tuple(&self, sequence: Self::Sequence) -> TCResult<ResponseValue> {
        Python::attach(|py| project::response_tuple(py, sequence.into_any(), self.typed))
            .map(ResponseValue::Value)
            .map_err(projection_error)
    }

    fn mapping(&self) -> TCResult<Self::Mapping> {
        Ok(Python::attach(|py| PyDict::new(py).unbind()))
    }

    fn contains(&self, map: &Self::Mapping, key: &Id) -> TCResult<bool> {
        Python::attach(|py| map.bind(py).contains(key.as_str())).map_err(invalid_response)
    }

    fn insert(&self, map: &mut Self::Mapping, key: Id, value: ResponseValue) -> TCResult<()> {
        let value = value.into_value()?;
        Python::attach(|py| project::insert(map.bind(py), key.as_str(), value, &self.budget))
            .map_err(projection_error)
    }

    fn map(&self, map: Self::Mapping) -> TCResult<ResponseValue> {
        Python::attach(|py| project::response_map(py, map.into_any(), self.typed))
            .map(ResponseValue::Value)
            .map_err(projection_error)
    }

    async fn collection(
        &self,
        root: bool,
        decoder: &mut ResponseDecoder,
        class: CollectionType,
        tag: Container,
    ) -> TCResult<ResponseValue> {
        if !root {
            return Err(TCError::unsupported(
                "nested HTTP collections must be requested separately",
            ));
        }

        if matches!(class, CollectionType::Tensor(_)) {
            let header = TensorHeader::open(decoder)
                .await
                .map_err(invalid_response)?;

            Ok(ResponseValue::Tensor {
                header: Box::new(header),
                tag,
            })
        } else {
            let payload = RowReader::open(class, decoder)
                .await
                .map_err(invalid_response)?;

            Ok(ResponseValue::Rows {
                class,
                payload: Box::new(payload),
                tag,
            })
        }
    }

    fn instance<'a>(
        &'a self,
        _decoder: &'a mut ResponseDecoder,
        _remaining: usize,
    ) -> BoxFuture<'a, TCResult<ResponseValue>> {
        Box::pin(async {
            Err(TCError::unsupported(
                "HTTP Class instances cannot be projected into Python",
            ))
        })
    }
}

async fn finish_collection(
    decoder: &mut ResponseDecoder,
    mut tag: Container,
    payload: Result<(), JsonError>,
) -> TCResult<()> {
    payload.map_err(invalid_response)?;
    tc_state::finish_state_tag(decoder, &mut tag)
        .await
        .map_err(invalid_response)?;

    finish(decoder).await
}

async fn finish(decoder: &mut ResponseDecoder) -> TCResult<()> {
    if decoder.is_eof().await.map_err(invalid_response)? {
        Ok(())
    } else {
        Err(invalid_response("unexpected trailing data"))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<HttpTransport>()?;
    Ok(())
}
