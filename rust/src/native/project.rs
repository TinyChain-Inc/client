//! Project native values into Python authoring forms and transport results.

use number_general::{Number, NumberInstance};
use pyo3::{
    IntoPyObjectExt,
    exceptions::PyTypeError,
    prelude::*,
    types::{PyBytes, PyComplex, PyDict, PyList, PyTuple},
};
use tc_collection::CollectionType;
use tc_ir::{Id, OpDef, OpRef, Scalar, TCRef};
use tc_value::{NumberType, Value};

use super::Budget;

#[cfg(feature = "http-client")]
impl Budget {
    // Charge the same structural node on either transport, independently of wire bytes.
    pub(crate) fn admit_state(&self) -> Result<(), super::Error> {
        self.charge(size_of::<tinychain::State>())
    }
}

#[cfg(feature = "http-client")]
impl super::Error {
    pub(crate) fn projection_failure(&self) -> Option<tc_error::TCError> {
        use tc_error::{ErrorKind, Pressure, PressureReason, TCError};

        match self {
            Self::Budget => Some(TCError::payload_too_large(
                "response projection exceeds its byte budget",
                Pressure::new(
                    "/host/resource/response/projection",
                    PressureReason::QuotaExceeded,
                ),
            )),
            Self::Python(error)
                if Python::attach(|py| {
                    error.is_instance_of::<pyo3::exceptions::PyNotImplementedError>(py)
                }) =>
            {
                Some(TCError::new(ErrorKind::NotImplemented, error.to_string()))
            }
            _ => None,
        }
    }
}

#[cfg(feature = "http-client")]
pub(crate) fn response_error(error: PyErr) -> PyErr {
    let error = super::Error::from(error);
    error
        .projection_failure()
        .map(crate::tc_error)
        .unwrap_or_else(|| error.into())
}

fn construct<'py>(
    py: Python<'py>,
    module: &str,
    name: &str,
    args: impl pyo3::call::PyCallArgs<'py>,
) -> PyResult<Py<PyAny>> {
    Ok(py.import(module)?.getattr(name)?.call1(args)?.unbind())
}

pub(crate) fn collection<'py>(
    py: Python<'py>,
    class: CollectionType,
    form: impl IntoPyObject<'py>,
) -> PyResult<Py<PyAny>> {
    let name = match class {
        CollectionType::BTree(_) => "BTree",
        CollectionType::Table(_) => "Table",
        CollectionType::Tensor(_) => "Tensor",
    };

    from_form(py, "tinychain.collection", name, form)
}

fn from_form<'py>(
    py: Python<'py>,
    module: &str,
    name: &str,
    form: impl IntoPyObject<'py>,
) -> PyResult<Py<PyAny>> {
    Ok(py
        .import(module)?
        .getattr(name)?
        .call_method1("_from_form", (form,))?
        .unbind())
}

pub(crate) fn sequence<T>(
    py: Python<'_>,
    items: impl IntoIterator<Item = T>,
    mut project: impl FnMut(T) -> PyResult<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let list = PyList::empty(py);
    for item in items {
        list.append(project(item)?)?;
    }

    Ok(list.into_any().unbind())
}

pub(crate) fn mapping<'a, T>(
    py: Python<'_>,
    items: impl IntoIterator<Item = (&'a Id, T)>,
    budget: &Budget,
    mut project: impl FnMut(T) -> PyResult<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let map = PyDict::new(py);
    for (key, item) in items {
        insert(&map, key.as_str(), project(item)?, budget)?;
    }

    Ok(map.into_any().unbind())
}

pub(crate) fn insert(
    map: &Bound<'_, PyDict>,
    key: &str,
    value: Py<PyAny>,
    budget: &Budget,
) -> PyResult<()> {
    budget.charge(key.len())?;
    map.set_item(key, value)
}

fn link_text(py: Python<'_>, link: &pathlink::Link, budget: &Budget) -> PyResult<Py<PyAny>> {
    let text = link.to_string();
    budget.charge(text.len())?;
    text.into_py_any(py)
}

#[cfg(feature = "http-client")]
pub(crate) fn response_class(
    py: Python<'_>,
    class: &tc_state::ClassDef,
    budget: &Budget,
) -> PyResult<Py<PyAny>> {
    let identity = link_text(py, class.identity(), budget)?;
    // The two scalar maps and their parent Link have the same cost as
    // ClassDef::definition(), without cloning its prototype.
    budget.charge(size_of::<[Scalar; 3]>() + size_of::<Value>())?;
    let definition = PyDict::new(py);
    let parent = link_text(py, class.extends(), budget)?;
    insert(&definition, "parent", parent, budget)?;
    let prototype = mapping(py, class.prototype(), budget, |item| {
        response_scalar(py, item, budget, false)
    })?;

    insert(&definition, "prototype", prototype, budget)?;

    let dict = PyDict::new(py);
    dict.set_item(identity, definition)?;
    Ok(dict.into_any().unbind())
}

pub(crate) fn tensor_item(
    py: Python<'_>,
    item: tc_collection::TensorItem,
    budget: &Budget,
) -> PyResult<Py<PyAny>> {
    use tc_collection::{TensorItem, TensorType};

    let dense = |block| collection(py, TensorType.into(), super::DenseBlock(block));

    match item {
        TensorItem::Entry(coord, value) => sparse_element(py, &coord, value, budget),
        TensorItem::Scalar(number) => number_element(py, number, budget),
        TensorItem::Dense(block) => dense(block),
        TensorItem::Sparse(key, block) => {
            budget.charge(std::mem::size_of_val(key.as_slice()))?;
            let key = PyTuple::new(py, key)?;
            if let Some(block) = block {
                (key, dense(block)?).into_py_any(py)
            } else {
                Ok(key.into_any().unbind())
            }
        }
    }
}

pub(crate) type TensorInfo = (String, Vec<u64>, Option<usize>);

pub(crate) fn tensor_info(dtype: NumberType, shape: &[u64], axis: Option<usize>) -> TensorInfo {
    (
        tc_value::number_type_path(&dtype).to_string(),
        shape.to_vec(),
        axis,
    )
}

pub(crate) fn iteration_error(error: tc_error::TCError) -> PyErr {
    if error.code() == tc_error::ErrorKind::BadRequest {
        PyTypeError::new_err(error.message().to_owned())
    } else {
        crate::tc_error(error)
    }
}

#[derive(Clone, Copy)]
enum Form {
    Typed,
    #[cfg(feature = "http-client")]
    Plain,
}

fn project_value(
    py: Python<'_>,
    value: &Value,
    budget: &Budget,
    mode: Form,
) -> PyResult<Py<PyAny>> {
    budget.charge(size_of::<Value>())?;
    let (class, form) = match value {
        Value::None => ("Null", py.None()),
        Value::String(text) => {
            budget.charge(text.len())?;
            ("String", text.as_str().into_py_any(py)?)
        }
        Value::Link(link) => ("Link", link_text(py, link, budget)?),
        Value::Bytes(bytes) => {
            budget.charge(bytes.len())?;
            ("Bytes", PyBytes::new(py, bytes).into_any().unbind())
        }
        Value::Number(number) => python_number(py, *number)?,
        Value::Tuple(values) => {
            let form = sequence(py, values, |item| project_value(py, item, budget, mode))?;
            return match mode {
                #[cfg(feature = "http-client")]
                Form::Plain => Ok(form),
                Form::Typed => Ok(py
                    .import("tinychain.state.scalar")?
                    .getattr("Tuple")?
                    .call_method1("_from_values", (form,))?
                    .unbind()),
            };
        }
    };

    match mode {
        #[cfg(feature = "http-client")]
        Form::Plain => Ok(form),
        Form::Typed => from_form(py, "tinychain.state.value", class, form),
    }
}

fn python_number(py: Python<'_>, number: Number) -> PyResult<(&'static str, Py<PyAny>)> {
    Ok(match number {
        Number::Bool(n) => ("Bool", bool::from(n).into_py_any(py)?),
        Number::Int(n) => {
            let class = if n.class() == number_general::IntType::I64 {
                "I64"
            } else {
                "Integer"
            };

            (class, i64::from(n).into_py_any(py)?)
        }
        Number::UInt(n) => ("U64", u64::from(n).into_py_any(py)?),
        Number::Float(n) => {
            let class = if n.class() == number_general::FloatType::F32 {
                "F32"
            } else {
                "F64"
            };

            (class, f64::from(n).into_py_any(py)?)
        }
        Number::Complex(n) => {
            let (re, im, class) = match n {
                number_general::Complex::C32(n) => (f64::from(n.re), f64::from(n.im), "C64"),
                number_general::Complex::C64(n) => (n.re, n.im, "C128"),
            };

            (
                class,
                PyComplex::from_doubles(py, re, im).into_any().unbind(),
            )
        }
    })
}

pub(crate) fn number_element(
    py: Python<'_>,
    value: Number,
    budget: &Budget,
) -> PyResult<Py<PyAny>> {
    budget.charge(size_of::<Value>())?;
    python_number(py, value).map(|(_, form)| form)
}

pub(crate) fn sparse_element(
    py: Python<'_>,
    coord: &[u64],
    value: Number,
    budget: &Budget,
) -> PyResult<Py<PyAny>> {
    budget.charge(std::mem::size_of_val(coord))?;
    (coord.into_py_any(py)?, number_element(py, value, budget)?).into_py_any(py)
}

pub(crate) fn scalar(py: Python<'_>, scalar: &Scalar, budget: &Budget) -> PyResult<Py<PyAny>> {
    project_scalar(py, scalar, budget, Form::Typed)
}

fn project_scalar(
    py: Python<'_>,
    scalar: &Scalar,
    budget: &Budget,
    mode: Form,
) -> PyResult<Py<PyAny>> {
    budget.charge(size_of::<Scalar>())?;
    let module = "tinychain.state.scalar";
    let autobox = |form| construct(py, module, "autobox", (form,));
    let child = |item| project_scalar(py, item, budget, mode);
    let typed = matches!(mode, Form::Typed);
    match scalar {
        Scalar::Map(values) => response_map(py, mapping(py, values, budget, child)?, typed),
        Scalar::Tuple(values) => response_tuple(py, sequence(py, values, child)?, typed),
        Scalar::Value(value) => project_value(py, value, budget, mode),
        Scalar::Ref(value) => {
            let form = reference(py, value, budget)?;
            if typed { autobox(form) } else { Ok(form) }
        }
        Scalar::Op(value) => {
            let form = opdef(py, value, budget)?;
            if typed {
                construct(py, module, "Scalar", (form,))
            } else {
                Ok(form)
            }
        }
    }
}

pub(crate) fn response_map(py: Python<'_>, form: Py<PyAny>, typed: bool) -> PyResult<Py<PyAny>> {
    if typed {
        from_form(py, "tinychain.state.scalar", "Map", form)
    } else {
        Ok(form)
    }
}

pub(crate) fn response_tuple(py: Python<'_>, form: Py<PyAny>, typed: bool) -> PyResult<Py<PyAny>> {
    if typed {
        from_form(py, "tinychain.state.scalar", "Tuple", form)
    } else {
        Ok(form)
    }
}

pub(crate) fn reference(py: Python<'_>, value: &TCRef, budget: &Budget) -> PyResult<Py<PyAny>> {
    budget.charge(size_of::<TCRef>())?;
    let module = "tinychain.state.scalar.refs";
    match value {
        TCRef::Id(id) => construct(
            py,
            module,
            "IdRef",
            (id.to_string().trim_start_matches('$'),),
        ),
        TCRef::Op(op) => match op {
            OpRef::Get((subject, key)) => construct(
                py,
                module,
                "GetOpRef",
                (subject.to_string(), scalar(py, key, budget)?),
            ),
            OpRef::Put((subject, key, value)) => construct(
                py,
                module,
                "PutOpRef",
                (
                    subject.to_string(),
                    scalar(py, key, budget)?,
                    scalar(py, value, budget)?,
                ),
            ),
            OpRef::Delete((subject, key)) => construct(
                py,
                module,
                "DeleteOpRef",
                (subject.to_string(), scalar(py, key, budget)?),
            ),
            OpRef::Post((subject, values)) => {
                let params = mapping(py, values.iter(), budget, |item| scalar(py, item, budget))?;
                construct(py, module, "PostOpRef", (subject.to_string(), params))
            }
        },
        TCRef::Cond(value) => construct(
            py,
            module,
            "Cond",
            (
                reference(py, &value.cond, budget)?,
                scalar(py, &value.then, budget)?,
                scalar(py, &value.or_else, budget)?,
            ),
        ),
        TCRef::After(value) => construct(
            py,
            module,
            "After",
            (
                scalar(py, &value.when, budget)?,
                scalar(py, &value.then, budget)?,
            ),
        ),
        TCRef::While(value) => construct(
            py,
            module,
            "While",
            (
                scalar(py, &value.cond, budget)?,
                scalar(py, &value.closure, budget)?,
                scalar(py, &value.state, budget)?,
            ),
        ),
        TCRef::ForEach(value) => construct(
            py,
            module,
            "ForEach",
            (
                scalar(py, &value.items, budget)?,
                scalar(py, &value.op, budget)?,
                value.item_name.as_str(),
            ),
        ),
    }
}

pub(crate) fn opdef(py: Python<'_>, op: &OpDef, budget: &Budget) -> PyResult<Py<PyAny>> {
    let form = PyList::empty(py);
    for (name, value) in op.form() {
        form.append((name.as_str(), scalar(py, value, budget)?))?;
    }

    let module = "tinychain.state.scalar.opdef";
    match op {
        OpDef::Get((key, _)) => construct(py, module, "GetOpDef", (key.as_str(), form)),
        OpDef::Put((key, value, _)) => {
            construct(py, module, "PutOpDef", (key.as_str(), value.as_str(), form))
        }
        OpDef::Post(_) => construct(py, module, "PostOpDef", (form,)),
        OpDef::Delete((key, _)) => construct(py, module, "DeleteOpDef", (key.as_str(), form)),
    }
}

#[cfg(feature = "http-client")]
pub(crate) fn materialized_value(
    py: Python<'_>,
    native: &Value,
    budget: &Budget,
) -> PyResult<Py<PyAny>> {
    project_value(py, native, budget, Form::Plain)
}

#[cfg(feature = "http-client")]
pub(crate) fn response_scalar(
    py: Python<'_>,
    native: &Scalar,
    budget: &Budget,
    typed: bool,
) -> PyResult<Py<PyAny>> {
    if typed && let Scalar::Value(native) = native {
        return project_value(py, native, budget, Form::Typed);
    }

    project_scalar(py, native, budget, Form::Plain)
}
