use std::path::PathBuf;
#[cfg(feature = "local-host")]
use std::sync::Arc;

use bytes::Bytes;
use futures::{Stream, future::Either, stream};
use pyo3::{
    buffer::PyBuffer,
    prelude::*,
    pybacked::PyBackedBytes,
    types::{PyByteArray, PyBytes},
};
use tc_error::{Pressure, PressureReason, TCError, TCResult};
use tokio::{fs::File, io::AsyncReadExt};

use crate::RequestBody;

const UPLOAD_CHUNK_BYTES: usize = 64 * 1024;

/// Inspect the source without reading the body before admission.
pub(crate) async fn source(raw: Py<PyAny>) -> PyResult<RequestBody> {
    let source = match Python::attach(|py| identify(raw.into_bound(py)))? {
        Either::Left((bytes, len)) => RequestBody::Bytes(bytes, len),
        Either::Right(path) => {
            let (file, len) = open(path).await.map_err(crate::tc_error)?;
            RequestBody::File(file, len)
        }
    };

    if source.exact() == Some(0) {
        return Err(crate::bad_request("empty WASM Library"));
    }

    Ok(source)
}

fn identify(value: Bound<'_, PyAny>) -> PyResult<Either<(Py<PyAny>, usize), PathBuf>> {
    if let Ok(bytes) = value.cast::<PyBytes>() {
        let len = bytes.as_bytes().len();
        return Ok(Either::Left((value.unbind(), len)));
    }

    if let Ok(bytes) = value.cast::<PyByteArray>() {
        let len = bytes.len();
        return Ok(Either::Left((value.unbind(), len)));
    }

    if !value.hasattr("__fspath__")? {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "expected bytes or a path for application/wasm",
        ));
    }

    value.extract().map(Either::Right)
}

pub(crate) fn bytes(value: Bound<'_, PyAny>, len: usize) -> PyResult<Bytes> {
    if let Ok(bytes) = value.cast::<PyBytes>() {
        return Ok(Bytes::from_owner(PyBackedBytes::from(bytes.clone())));
    }

    buffer(&value, len)?.to_vec(value.py()).map(Bytes::from)
}

fn buffer(value: &Bound<'_, PyAny>, len: usize) -> PyResult<PyBuffer<u8>> {
    // An exported buffer prevents resizing during the bounded copy.
    let buffer = PyBuffer::<u8>::get(value)?;
    if buffer.len_bytes() != len {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "WASM bytearray changed size before upload",
        ));
    }

    Ok(buffer)
}

async fn open(path: PathBuf) -> TCResult<(File, usize)> {
    // Avoid opening devices or pipes as upload sources.
    if !tokio::fs::metadata(&path)
        .await
        .map_err(TCError::bad_request)?
        .is_file()
    {
        return Err(TCError::bad_request("expected a regular WASM file"));
    }

    let file = File::open(path).await.map_err(TCError::bad_request)?;
    let metadata = file.metadata().await.map_err(TCError::bad_request)?;
    if !metadata.is_file() {
        return Err(TCError::bad_request("expected a regular WASM file"));
    }

    let len = usize::try_from(metadata.len()).map_err(|_| {
        TCError::payload_too_large(
            "WASM file exceeds the request body bound",
            Pressure::new("/host/resource/request/body", PressureReason::QuotaExceeded),
        )
    })?;

    Ok((file, len))
}

pub(crate) fn chunks(file: File, len: usize) -> impl Stream<Item = TCResult<Bytes>> {
    stream::try_unfold((file, len), |(mut file, remaining)| async move {
        if remaining == 0 {
            return Ok(None);
        }

        let count = remaining.min(UPLOAD_CHUNK_BYTES);
        let remaining = remaining - count;
        let last = remaining == 0;
        let mut chunk = vec![0; count];
        read_exact(&mut file, &mut chunk, last).await?;
        Ok(Some((Bytes::from(chunk), (file, remaining))))
    })
}

#[cfg(feature = "local-host")]
pub(crate) fn module(value: &Bound<'_, PyAny>, len: usize) -> PyResult<Arc<[u8]>> {
    if let Ok(bytes) = value.cast::<PyBytes>() {
        return Ok(Arc::from(bytes.as_bytes()));
    }

    let source = buffer(value, len)?;
    let mut bytes: Arc<[u8]> = std::iter::repeat_n(0, len).collect();
    source.copy_to_slice(
        value.py(),
        Arc::get_mut(&mut bytes).expect("new WASM upload buffer"),
    )?;

    Ok(bytes)
}

#[cfg(feature = "local-host")]
pub(crate) async fn read(mut file: File, len: usize) -> PyResult<Arc<[u8]>> {
    let mut bytes: Arc<[u8]> = std::iter::repeat_n(0, len).collect();
    let buffer = Arc::get_mut(&mut bytes).expect("new WASM upload buffer");
    read_exact(&mut file, buffer, true)
        .await
        .map_err(crate::tc_error)?;

    Ok(bytes)
}

async fn read_exact(file: &mut File, buffer: &mut [u8], last: bool) -> TCResult<()> {
    file.read_exact(buffer)
        .await
        .map_err(TCError::bad_request)?;

    if last && file.read(&mut [0]).await.map_err(TCError::bad_request)? != 0 {
        return Err(TCError::bad_request("WASM file grew during upload"));
    }

    Ok(())
}
