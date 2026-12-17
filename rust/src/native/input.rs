//! Normalize Python authoring forms before native execution or HTTP encoding.

use std::{
    collections::{BTreeMap, VecDeque, btree_map},
    sync::Arc,
};

#[cfg(feature = "http-client")]
use futures::{Stream, stream};
use number_general::{Number, NumberInstance};
use pyo3::{
    prelude::*,
    types::{
        PyBool, PyByteArray, PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple,
    },
};
use safecast::TryCastFrom;
#[cfg(feature = "http-client")]
use tc_collection::CollectionType;
use tc_ir::{After, Cond, ForEach, Id, IdRef, Map, OpDef, OpRef, Scalar, Subject, TCRef, While};
use tc_value::{Value, class::number_type_from_path};

#[cfg(feature = "http-client")]
use super::DenseBlock;
use super::{Budget, Error, children};

pub(crate) enum Node {
    Map(VecDeque<Py<PyAny>>),
    Tuple(VecDeque<Py<PyAny>>),
    Scalar(Scalar),
    #[cfg(feature = "http-client")]
    Tensor(tc_collection::DenseBlock),
    #[cfg(feature = "http-client")]
    Rows(Rows),
}

#[cfg(feature = "http-client")]
pub(crate) struct Rows {
    pub(crate) class: CollectionType,
    schema: Value,
    rows: Py<PyTuple>,
}

#[cfg(feature = "http-client")]
impl Rows {
    pub(crate) fn into_parts(
        self,
        budget: Budget,
    ) -> (Value, impl Stream<Item = Result<Value, Error>> + Unpin) {
        let len = Python::attach(|py| self.rows.bind(py).len());
        let rows = (0..len).map(move |index| {
            Python::attach(|py| value(&self.rows.bind(py).get_item(index)?, &budget))
        });

        (self.schema, stream::iter(rows))
    }
}

// A hook can supply a typed result or forward its underlying Python form.
// Move typed results out once and keep their admission tied to this operation.
#[pyclass]
struct Lowered {
    budget: Budget,
    remaining: usize,
    node: Option<Node>,
}

#[pyclass(frozen)]
struct Lowering {
    budget: Budget,
    remaining: usize,
    request: bool,
}

fn too_deep() -> Error {
    Error::Message("Scalar composition exceeds nesting limit".into())
}

pub(super) fn primitive(
    raw: &Bound<'_, PyAny>,
    charge: impl FnOnce(usize) -> Result<(), Error>,
) -> Result<Option<Value>, Error> {
    let value = if raw.is_none() {
        Value::None
    } else if raw.is_instance_of::<PyBool>() {
        Number::from(raw.extract::<bool>()?).into()
    } else if raw.is_instance_of::<PyInt>() {
        if let Ok(n) = raw.extract::<i64>() {
            Number::from(n).into()
        } else {
            Number::from(raw.extract::<u64>()?).into()
        }
    } else if raw.is_instance_of::<PyFloat>() {
        Number::from(raw.extract::<f64>()?).into()
    } else if let Ok(n) = raw.cast::<PyComplex>() {
        Number::from([n.real(), n.imag()]).into()
    } else if let Ok(text) = raw.cast::<PyString>() {
        let text = text.to_str()?;
        charge(text.len())?;
        return Ok(Some(text.to_owned().into()));
    } else if let Ok(bytes) = raw.cast::<PyBytes>() {
        let bytes = bytes.as_bytes();
        charge(bytes.len())?;
        return Ok(Some(Arc::<[u8]>::from(bytes).into()));
    } else if let Ok(bytes) = raw.cast::<PyByteArray>() {
        charge(bytes.len())?;
        return Ok(Some(Arc::<[u8]>::from(bytes.to_vec()).into()));
    } else {
        return Ok(None);
    };

    charge(0)?;
    Ok(Some(value))
}

#[cfg(feature = "http-client")]
pub(crate) fn definition(
    raw: &Bound<'_, PyAny>,
    budget: &Budget,
) -> Result<tinychain::Definition, Error> {
    let body = raw.cast::<PyDict>()?;
    let (identity, form) = body
        .iter()
        .next()
        .filter(|_| body.len() == 1)
        .ok_or_else(|| Error::Message("expected one application identity".into()))?;

    let identity = identity.cast::<PyString>()?.to_str()?;
    budget.charge(identity.len())?;
    let identity = identity
        .parse::<pathlink::Link>()
        .map_err(|error| Error::Message(error.to_string()))?;

    Ok(tinychain::Definition(identity, scalar(&form, budget)?))
}

pub(crate) fn scalar(raw: &Bound<'_, PyAny>, budget: &Budget) -> Result<Scalar, Error> {
    let remaining = tc_ir::MAX_SCALAR_DEPTH;
    let scalar = scalar_at(raw, budget, remaining)?;
    if !scalar.within_depth(remaining) {
        return Err(too_deep());
    }

    Ok(scalar)
}

pub(crate) fn value(raw: &Bound<'_, PyAny>, budget: &Budget) -> Result<Value, Error> {
    into_value(scalar(raw, budget)?)
}

fn into_value(scalar: Scalar) -> Result<Value, Error> {
    Value::opt_cast_from(scalar).ok_or_else(|| Error::Message("expected a literal Value".into()))
}

fn scalar_at(raw: &Bound<'_, PyAny>, budget: &Budget, remaining: usize) -> Result<Scalar, Error> {
    let py = raw.py();
    match normalize(raw, budget, remaining, false)? {
        Node::Scalar(scalar) => Ok(scalar),
        Node::Map(children) => scalar_map(children, py, budget, remaining - 1).map(Scalar::Map),
        Node::Tuple(children) => children
            .into_iter()
            .map(|value| scalar_at(value.bind(py), budget, remaining - 1))
            .collect::<Result<_, _>>()
            .map(Scalar::Tuple),
        #[cfg(feature = "http-client")]
        Node::Tensor(_) | Node::Rows(_) => Err(Error::Message("expected a Scalar".into())),
    }
}

fn scalar_map(
    mut children: VecDeque<Py<PyAny>>,
    py: Python<'_>,
    budget: &Budget,
    remaining: usize,
) -> Result<Map<Scalar>, Error> {
    let mut map = Map::new();
    while let Some(key) = children.pop_front() {
        let entry = map_entry(&mut map, key.bind(py), budget)?;
        let value = children.pop_front().expect("snapshotted map entry");
        entry.insert(scalar_at(value.bind(py), budget, remaining)?);
    }

    Ok(map)
}

pub(crate) fn map_entry<'a, T>(
    map: &'a mut BTreeMap<Id, T>,
    key: &Bound<'_, PyAny>,
    budget: &Budget,
) -> Result<btree_map::VacantEntry<'a, Id, T>, Error> {
    // Distinct Python string subclasses can have the same native ID.
    match map.entry(map_key(key, budget)?) {
        btree_map::Entry::Vacant(entry) => Ok(entry),
        btree_map::Entry::Occupied(_) => Err(Error::Message("duplicate state map member".into())),
    }
}

pub(crate) fn map_key(key: &Bound<'_, PyAny>, budget: &Budget) -> Result<Id, Error> {
    let key = key
        .cast::<PyString>()
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?
        .to_str()?;

    budget.charge(key.len())?;
    key.parse()
        .map_err(|err| Error::Python(pyo3::exceptions::PyValueError::new_err(format!("{err}"))))
}

#[cfg(feature = "http-client")]
pub(crate) fn node(
    raw: &Bound<'_, PyAny>,
    budget: &Budget,
    remaining: usize,
) -> Result<Node, Error> {
    let node = normalize(raw, budget, remaining, true)?;
    if let Node::Scalar(scalar) = &node
        && !scalar.within_depth(remaining)
    {
        return Err(too_deep());
    }

    Ok(node)
}

fn normalize(
    raw: &Bound<'_, PyAny>,
    budget: &Budget,
    remaining: usize,
    request: bool,
) -> Result<Node, Error> {
    let py = raw.py();
    let mut raw = raw.clone();
    // Forwarding a wrapper does not consume structural depth. Bound this loop
    // independently so a cycle of wrappers cannot keep lowering indefinitely.
    for _ in 0..=tc_value::MAX_VALUE_DEPTH {
        let map = raw.is_instance_of::<PyDict>();
        if map || raw.is_instance_of::<PyList>() || raw.is_instance_of::<PyTuple>() {
            if remaining == 0 {
                return Err(too_deep());
            }

            budget.charge(size_of::<Scalar>())?;
            let children = children(&raw, map, |bytes| budget.charge(bytes))?;
            return Ok(if map {
                Node::Map(children)
            } else {
                Node::Tuple(children)
            });
        }

        if let Some(value) = primitive(&raw, |bytes| {
            budget.charge(
                bytes
                    .checked_add(size_of::<Scalar>())
                    .ok_or(Error::Budget)?,
            )
        })? {
            return Ok(Node::Scalar(value.into()));
        }

        if let Ok(mut lowered) = raw.extract::<PyRefMut<'_, Lowered>>() {
            if lowered.remaining != remaining || !lowered.budget.same(budget) {
                return Err(Error::Message(
                    "authoring result belongs to another lowering scope".into(),
                ));
            }

            return lowered
                .node
                .take()
                .ok_or_else(|| Error::Message("authoring result already consumed".into()));
        }

        #[cfg(feature = "http-client")]
        if let Ok(tensor) = raw.extract::<PyRef<'_, DenseBlock>>() {
            budget.charge(tensor.0.retained_bytes())?;
            return Ok(Node::Tensor(tensor.0.clone()));
        }

        #[cfg(feature = "http-client")]
        if raw.is_instance_of::<crate::rows::CollectionRows>() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "live collections expose their contents through iteration",
            )
            .into());
        }

        budget.charge(size_of::<Py<PyAny>>())?;
        let scope = Py::new(
            py,
            Lowering {
                budget: budget.clone(),
                remaining,
                request,
            },
        )?;

        let form = py
            .import("tinychain._native")?
            .call_method1("_lower_leaf", (&raw, scope))?;

        if raw.is(&form) {
            return Err(Error::Message("cyclic Python authoring form".into()));
        }

        raw = form;
    }

    Err(too_deep())
}

fn message(error: impl std::fmt::Display) -> Error {
    Error::Message(error.to_string())
}

impl Lowering {
    fn publish(&self, node: Node) -> Lowered {
        Lowered {
            budget: self.budget.clone(),
            remaining: self.remaining,
            node: Some(node),
        }
    }

    fn wrap(&self, inner: impl Into<Scalar>) -> Result<Lowered, Error> {
        self.budget.charge(size_of::<Scalar>())?;
        Ok(self.publish(Node::Scalar(inner.into())))
    }

    fn descend(&self) -> Result<usize, Error> {
        self.remaining.checked_sub(1).ok_or_else(too_deep)
    }

    fn child(&self, raw: &Bound<'_, PyAny>) -> Result<Scalar, Error> {
        scalar_at(raw, &self.budget, self.descend()?)
    }

    fn id(&self, name: &str) -> Result<Id, Error> {
        self.budget.charge(name.len())?;
        name.parse().map_err(message)
    }

    fn subject(&self, subject: &str) -> Result<Subject, Error> {
        self.budget.charge(subject.len())?;
        subject.parse().map_err(message)
    }

    fn fields(&self, values: &Bound<'_, PyDict>) -> Result<Map<Scalar>, Error> {
        let remaining = self.descend()?;
        let children = children(values.as_any(), true, |bytes| self.budget.charge(bytes))?;
        scalar_map(children, values.py(), &self.budget, remaining)
    }
}

#[pymethods]
impl Lowering {
    #[getter]
    fn request(&self) -> bool {
        self.request
    }

    fn link(&self, text: &str) -> Result<Lowered, Error> {
        self.budget.charge(text.len())?;
        self.wrap(Value::from(
            text.parse::<pathlink::Link>().map_err(message)?,
        ))
    }

    fn number(&self, raw: &Bound<'_, PyAny>, dtype: &str) -> Result<Lowered, Error> {
        let Some(Value::Number(number)) = primitive(raw, |bytes| self.budget.charge(bytes))? else {
            return Err(Error::Message("expected a number".into()));
        };

        let path = dtype.parse::<pathlink::PathBuf>().map_err(message)?;
        let dtype = number_type_from_path(&path)
            .ok_or_else(|| Error::Message("expected numerical type path".into()))?;

        self.wrap(Value::from(number.try_into_type(dtype).map_err(message)?))
    }

    fn value_tuple(&self, raw: &Bound<'_, PyList>) -> Result<Lowered, Error> {
        let value = into_value(scalar_at(raw.as_any(), &self.budget, self.remaining)?)?;
        Ok(self.publish(Node::Scalar(value.into())))
    }

    fn idref(&self, name: &str) -> Result<Lowered, Error> {
        self.wrap(TCRef::Id(IdRef::new(self.id(name)?)))
    }

    fn get(&self, subject: &str, key: &Bound<'_, PyAny>) -> Result<Lowered, Error> {
        self.wrap(TCRef::Op(OpRef::Get((
            self.subject(subject)?,
            self.child(key)?,
        ))))
    }

    fn put(
        &self,
        subject: &str,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> Result<Lowered, Error> {
        self.wrap(TCRef::Op(OpRef::Put((
            self.subject(subject)?,
            self.child(key)?,
            self.child(value)?,
        ))))
    }

    fn post(&self, subject: &str, params: &Bound<'_, PyDict>) -> Result<Lowered, Error> {
        self.wrap(TCRef::Op(OpRef::Post((
            self.subject(subject)?,
            self.fields(params)?,
        ))))
    }

    fn delete(&self, subject: &str, key: &Bound<'_, PyAny>) -> Result<Lowered, Error> {
        self.wrap(TCRef::Op(OpRef::Delete((
            self.subject(subject)?,
            self.child(key)?,
        ))))
    }

    fn opdef(
        &self,
        method: &str,
        parameters: &Bound<'_, PyTuple>,
        form: &Bound<'_, PyTuple>,
    ) -> Result<Lowered, Error> {
        self.descend()?;
        let arity = parameters.len();
        let mut parameters = parameters.iter();
        let mut parameter = || -> Result<Id, Error> {
            let raw = parameters
                .next()
                .ok_or_else(|| Error::Message("missing operation parameter".into()))?;

            self.id(raw.cast::<PyString>()?.to_str()?)
        };

        self.budget.charge(
            form.len()
                .checked_mul(size_of::<(Id, Scalar)>())
                .ok_or(Error::Budget)?,
        )?;

        let mut providers = Vec::with_capacity(form.len());
        for entry in form.iter() {
            let (key, value) = entry.extract::<(Bound<'_, PyString>, Bound<'_, PyAny>)>()?;
            providers.push((self.id(key.to_str()?)?, self.child(&value)?));
        }

        let op = match (method, arity) {
            ("GET", 1) => OpDef::Get((parameter()?, providers)),
            ("PUT", 2) => OpDef::Put((parameter()?, parameter()?, providers)),
            ("POST", 0) => OpDef::Post(providers),
            ("DELETE", 1) => OpDef::Delete((parameter()?, providers)),
            _ => {
                return Err(Error::Message(
                    "invalid operation definition parameters".into(),
                ));
            }
        };

        op.validate().map_err(message)?;
        self.wrap(Scalar::Op(op))
    }

    fn cond(
        &self,
        condition: &Bound<'_, PyAny>,
        then: &Bound<'_, PyAny>,
        or_else: &Bound<'_, PyAny>,
    ) -> Result<Lowered, Error> {
        let Scalar::Ref(condition) = self.child(condition)? else {
            return Err(Error::Message("expected a native reference".into()));
        };

        self.wrap(TCRef::Cond(Box::new(Cond::new(
            *condition,
            self.child(then)?,
            self.child(or_else)?,
        ))))
    }

    fn after(&self, when: &Bound<'_, PyAny>, then: &Bound<'_, PyAny>) -> Result<Lowered, Error> {
        self.wrap(TCRef::After(Box::new(After::new(
            self.child(when)?,
            self.child(then)?,
        ))))
    }

    fn while_loop(
        &self,
        condition: &Bound<'_, PyAny>,
        op: &Bound<'_, PyAny>,
        state: &Bound<'_, PyAny>,
    ) -> Result<Lowered, Error> {
        self.wrap(TCRef::While(Box::new(While::new(
            self.child(condition)?,
            self.child(op)?,
            self.child(state)?,
        ))))
    }

    fn for_each(
        &self,
        items: &Bound<'_, PyAny>,
        op: &Bound<'_, PyAny>,
        name: &str,
    ) -> Result<Lowered, Error> {
        self.wrap(TCRef::ForEach(Box::new(ForEach::new(
            self.child(items)?,
            self.child(op)?,
            self.id(name)?,
        ))))
    }

    #[cfg(feature = "http-client")]
    fn rows(
        &self,
        class: &str,
        schema: &Bound<'_, PyAny>,
        rows: Py<PyTuple>,
    ) -> Result<Lowered, Error> {
        use tc_value::class::NativeClass;

        let path = class.parse::<pathlink::PathBuf>().map_err(message)?;
        let class = CollectionType::from_path(&path)
            .ok_or_else(|| Error::Message("expected a collection class".into()))?;

        let schema = value(schema, &self.budget)?;
        Ok(self.publish(Node::Rows(Rows {
            class,
            schema,
            rows,
        })))
    }
}
