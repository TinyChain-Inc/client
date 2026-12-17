use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::Mutex,
};

use futures::{FutureExt, TryStreamExt, stream::BoxStream};
use number_general::{ComplexType, FloatType, IntType, Number, NumberType, UIntType};
use pyo3::{
    exceptions::{PyValueError, PyZeroDivisionError},
    prelude::*,
    types::{PyBool, PyComplex, PyDict, PyFloat, PyInt, PyIterator, PyTuple},
};
use tc_ir::Scalar;
use tc_value::{Value, class::number_type_from_path, string::TCStringExt};

use super::{Budget, DEFAULT_LIMIT, Error, input, project};

fn bad(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyfunction]
fn _link_text(text: &str) -> PyResult<String> {
    if text.len() > DEFAULT_LIMIT {
        return Err(Error::Budget.into());
    }

    Ok(text.parse::<pathlink::Link>().map_err(bad)?.to_string())
}

#[pyfunction]
fn _value_binary(
    py: Python<'_>,
    method: &str,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let budget = Budget::new(DEFAULT_LIMIT);
    let left = input::value(left, &budget)?;
    let right = input::value(right, &budget)?;
    let result = match method {
        "eq" => Value::from(left == right),
        "ne" => Value::from(left != right),
        _ => {
            let (Value::Number(left), Value::Number(right)) = (left, right) else {
                return Err(bad("expected two numbers"));
            };

            let operation =
                tc_ir::binary_number(method).ok_or_else(|| bad("unknown numeric operation"))?;

            let result = operation(left, right).map_err(|error| match error.kind() {
                number_general::ErrorKind::DivisionByZero => {
                    PyZeroDivisionError::new_err(error.to_string())
                }
                _ => bad(error),
            })?;

            Value::Number(result)
        }
    };

    project::scalar(py, &Scalar::from(result), &budget)
}

#[pyfunction]
fn _render_string(template: &str, params: &Bound<'_, PyDict>) -> PyResult<String> {
    let budget = Budget::new(DEFAULT_LIMIT);
    let mut children = super::children(params.as_any(), true, |bytes| budget.charge(bytes))?;
    let mut values = std::collections::BTreeMap::new();
    while let Some(key) = children.pop_front() {
        let entry = input::map_entry(&mut values, key.bind(params.py()), &budget)?;
        let value = children.pop_front().expect("snapshotted map entry");
        entry.insert(input::value(value.bind(params.py()), &budget)?);
    }

    template.render(&values).map_err(bad)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_link_text, module)?)?;
    module.add_function(wrap_pyfunction!(_value_binary, module)?)?;
    module.add_function(wrap_pyfunction!(_render_string, module)?)?;
    module.add_function(wrap_pyfunction!(_tensor_dtype_path, module)?)?;
    module.add_function(wrap_pyfunction!(_tensor_input, module)?)?;
    Ok(())
}

const TENSOR_DTYPES: &[(&str, &str, NumberType)] = &[
    ("i8", "int8", NumberType::Int(IntType::I8)),
    ("i16", "int16", NumberType::Int(IntType::I16)),
    ("i32", "int32", NumberType::Int(IntType::I32)),
    ("i64", "int64", NumberType::Int(IntType::I64)),
    ("u8", "uint8", NumberType::UInt(UIntType::U8)),
    ("u16", "uint16", NumberType::UInt(UIntType::U16)),
    ("u32", "uint32", NumberType::UInt(UIntType::U32)),
    ("u64", "uint64", NumberType::UInt(UIntType::U64)),
    ("f32", "float32", NumberType::Float(FloatType::F32)),
    ("f64", "float64", NumberType::Float(FloatType::F64)),
    ("c32", "complex32", NumberType::Complex(ComplexType::C32)),
    ("c64", "complex64", NumberType::Complex(ComplexType::C64)),
];

fn tensor_dtype(name: &str) -> Option<NumberType> {
    if name.starts_with('/') {
        let path = name.parse::<pathlink::PathBuf>().ok()?;
        let dtype = number_type_from_path(&path)?;
        return TENSOR_DTYPES
            .iter()
            .any(|(_, _, known)| *known == dtype)
            .then_some(dtype);
    }

    let name = name.trim();
    TENSOR_DTYPES
        .iter()
        .find(|(short, long, _)| {
            name.eq_ignore_ascii_case(short) || name.eq_ignore_ascii_case(long)
        })
        .map(|(_, _, dtype)| *dtype)
}

#[pyfunction]
fn _tensor_dtype_path(name: &str) -> Option<String> {
    tensor_dtype(name).map(|dtype| tc_value::number_type_path(&dtype).to_string())
}

#[pyfunction]
fn _tensor_input<'py>(
    dtype: &str,
    shape: &Bound<'py, PyAny>,
    contents: &Bound<'py, PyAny>,
    sparse: bool,
    axis: Option<&Bound<'py, PyAny>>,
) -> PyResult<(project::TensorInfo, Bound<'py, PyTuple>)> {
    let budget = Budget::new(DEFAULT_LIMIT);
    let dtype = tensor_dtype(dtype).ok_or_else(|| bad("expected a concrete Tensor dtype"))?;
    let shape = input::value(shape, &budget)?;
    let mut fields = vec![
        Value::from(tc_value::number_type_path(&dtype).to_string()),
        shape,
    ];

    if sparse {
        fields.push(match axis {
            Some(axis) => input::value(axis, &budget)?,
            None => Value::from("sparse"),
        });
    }

    let (dtype, shape, axis) = tc_collection::TensorType
        .parse_schema(Value::Tuple(fields))
        .map_err(bad)?;

    // An iterator can yield newly allocated objects, including numeric subclasses
    // with arbitrary attributes. Retain only bounded Python numeric primitives.
    let number = |value: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        if !(value.is_instance_of::<PyInt>()
            || value.is_instance_of::<PyFloat>()
            || value.is_instance_of::<PyComplex>())
        {
            return Err(bad("expected a numeric Tensor value"));
        }

        let Some(Value::Number(number)) = input::primitive(&value, |_| Ok(()))? else {
            return Err(bad("expected a numeric Tensor value"));
        };

        if value.is_exact_instance_of::<PyInt>()
            || value.is_exact_instance_of::<PyFloat>()
            || value.is_exact_instance_of::<PyComplex>()
            || value.is_exact_instance_of::<PyBool>()
        {
            Ok(value)
        } else {
            project::number_element(value.py(), number, &budget)
                .map(|value| value.into_bound(contents.py()))
        }
    };

    let mut rows = Vec::new();
    if !contents.is_none() {
        let dense_len = if sparse {
            None
        } else {
            let count = usize::try_from(shape.iter().product::<u64>()).map_err(bad)?;
            budget.charge(count.saturating_mul(size_of::<Number>()))?;
            Some(count)
        };

        for row in contents.try_iter()? {
            let row = row?;
            if let Some(len) = dense_len {
                if rows.len() == len {
                    return Err(bad("too many dense Tensor values"));
                }

                rows.push(number(row)?);
            } else {
                budget.charge(size_of::<Number>())?;
                let (coord, value) = row.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
                let coord = super::children(&coord, false, |bytes| budget.charge(bytes))?;
                let coord = coord
                    .into_iter()
                    .map(|index| number(index.into_bound(row.py())))
                    .collect::<PyResult<Vec<_>>>()?;

                let coord = PyTuple::new(row.py(), coord)?;
                rows.push(PyTuple::new(row.py(), [coord.into_any(), number(value)?])?.into_any());
            }
        }
    }

    let info = project::tensor_info(dtype, &shape, axis);
    Ok((info, PyTuple::new(contents.py(), rows)?))
}

#[pyclass(frozen)]
pub(crate) struct DenseBlock(pub(super) tc_collection::DenseBlock);

#[pymethods]
impl DenseBlock {
    fn __eq__(&self, other: &Self) -> bool {
        self.0 == other.0
    }

    fn __hash__(&self) -> u64 {
        let mut hash = DefaultHasher::new();
        self.0.hash(&mut hash);
        hash.finish()
    }

    fn tensor_info(&self) -> project::TensorInfo {
        project::tensor_info(self.0.dtype(), self.0.shape(), None)
    }

    fn tensor_elements<'py>(block: Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        block.as_any().try_iter()
    }

    #[pyo3(signature = (keys_only=None))]
    fn tensor_items(&self, keys_only: Option<bool>) -> PyResult<DenseItems> {
        tc_collection::TensorItems::validate_iteration(self.0.shape(), None, keys_only)
            .map_err(project::iteration_error)?;

        let items = self
            .0
            .clone()
            .items(DEFAULT_LIMIT)
            .map_err(project::iteration_error)?;

        Ok(DenseItems {
            items: Some(Mutex::new(items)),
        })
    }

    fn __getitem__(&self, py: Python<'_>, index: usize) -> PyResult<Py<PyAny>> {
        let value = self.0.get(index).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err("Tensor row index out of range")
        })?;

        project::number_element(py, value, &Budget::new(DEFAULT_LIMIT))
    }
}

#[pyclass]
struct DenseItems {
    items: Option<Mutex<BoxStream<'static, tc_error::TCResult<tc_collection::TensorItem>>>>,
}

#[pymethods]
impl DenseItems {
    fn __iter__(items: PyRef<'_, Self>) -> PyRef<'_, Self> {
        items
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let Some(items) = &mut self.items else {
            return Ok(None);
        };

        let result = items
            .get_mut()
            .expect("dense cursor poisoned")
            .try_next()
            .now_or_never()
            .expect("in-memory Tensor elements are synchronous")
            .map_err(crate::tc_error)
            .and_then(|item| {
                item.map(|item| project::tensor_item(py, item, &Budget::new(DEFAULT_LIMIT)))
                    .transpose()
            });

        if !matches!(result, Ok(Some(_))) {
            self.items = None;
        }

        result
    }
}
