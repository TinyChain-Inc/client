mod authoring;
mod kernel;
mod types;

pub(super) use crate::{native::wait, tc_error};

fn body_too_large() -> tc_error::TCError {
    use tc_error::{Pressure, PressureReason, TCError};

    TCError::payload_too_large(
        "native request body exceeds its bound",
        Pressure::new("/host/resource/request/body", PressureReason::QuotaExceeded),
    )
}

pub use kernel::register_python_api;

#[cfg(test)]
#[path = "../../tests/unit/runtime.rs"]
mod tests;
