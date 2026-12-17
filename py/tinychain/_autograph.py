from __future__ import annotations

import ast
import copy
import inspect
import textwrap
from builtins import slice as _slice
from dataclasses import dataclass
from typing import Callable


class AutographError(ValueError):
    pass


class AutographSyntaxError(AutographError):
    pass


class AutographNameError(AutographError):
    pass


class AutographControlFlowError(AutographError):
    pass


class AutographAssignmentError(AutographError):
    pass


class AutographMixedContextError(AutographError):
    pass


_RESERVED_NAMES = {
    "self",
    "cxt",
    "ctx",
    "txn",
    "result",
    "bind",
    "bind_auto",
    "form",
    "value",
    "_tc_autograph",
    "_tc_cxt",
}

_ALLOWED_GLOBALS = {
    "slice",
    "tc",
}


@dataclass
class _IfAssignments:
    map_expr: ast.expr
    names: list[str]


def transform(form, *, source: str | None = None):
    sig = inspect.signature(form)
    params = list(sig.parameters.values())
    if not params or params[0].name != "self":
        raise AutographSyntaxError("autograph requires a method whose first parameter is `self`")

    injected = {"cxt", "ctx", "txn"}
    if any(param.name in injected for param in params[1:]):
        raise AutographMixedContextError("explicit cxt/ctx/txn parameters are not supported in autograph mode")

    src = source if source is not None else inspect.getsource(form)
    src = textwrap.dedent(src)
    mod = ast.parse(src)
    fn = _find_function(mod, form.__name__)
    if fn is None:
        raise AutographSyntaxError(f"autograph could not locate function {form.__name__}")

    arg_names = {param.name for param in params[1:]}
    transformer = _AutographTransformer(arg_names)
    new_fn = transformer.transform(fn)
    new_mod = ast.Module(body=[new_fn], type_ignores=[])
    ast.fix_missing_locations(new_mod)

    globals_dict = dict(form.__globals__)
    if form.__closure__:
        for name, cell in zip(form.__code__.co_freevars, form.__closure__, strict=True):
            globals_dict[name] = cell.cell_contents

    filename = inspect.getsourcefile(form) or "<autograph>"
    exec(compile(new_mod, filename, "exec"), globals_dict)
    transformed = globals_dict[form.__name__]
    transformed.__defaults__ = form.__defaults__
    transformed.__kwdefaults__ = form.__kwdefaults__
    transformed.__annotations__ = getattr(form, "__annotations__", {}).copy()
    transformed.__doc__ = form.__doc__
    transformed.__module__ = form.__module__
    return transformed


def _find_function(mod: ast.Module, name: str) -> ast.FunctionDef | None:
    for node in mod.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


class _AutographTransformer(ast.NodeTransformer):
    def __init__(self, params: set[str]) -> None:
        self._params = params
        self._locals: set[str] = set()
        self._temp_counter = 0

    def transform(self, fn: ast.FunctionDef) -> ast.FunctionDef:
        self._source_names = {node.id for node in ast.walk(fn) if isinstance(node, ast.Name)}
        if any(isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) for node in ast.walk(fn)):
            if any(isinstance(stmt, (ast.If, ast.While, ast.For)) for stmt in fn.body):
                raise AutographControlFlowError("Tensor assignment requires a straight-line route")

        fn = ast.FunctionDef(
            name=fn.name,
            args=fn.args,
            body=self._transform_body(fn.body),
            decorator_list=[],
            returns=fn.returns,
            type_comment=fn.type_comment,
        )
        return fn

    def _transform_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
            out.append(body[0])
            body = body[1:]

        out.extend(self._autograph_preamble())
        i = 0
        while i < len(body):
            stmt = body[i]
            # Ergonomic sugar: `if cond: return x; return y` lowers to one Cond return.
            if (
                isinstance(stmt, ast.If)
                and not stmt.orelse
                and _is_return_branch(stmt.body)
                and i + 1 < len(body)
                and isinstance(body[i + 1], ast.Return)
            ):
                stmt = ast.If(test=stmt.test, body=stmt.body, orelse=[body[i + 1]])
                out.extend(self._lower_stmt(stmt))
                i += 2
                continue

            out.extend(self._lower_stmt(stmt))
            i += 1
        if not isinstance(out[-1], ast.Return):
            out.append(self._result_return(ast.Constant(value=None)))
        return out

    def _autograph_preamble(self) -> list[ast.stmt]:
        import_stmt = ast.Import(names=[ast.alias(name="tinychain", asname="_tc_autograph")])
        ctx_stmt = ast.Assign(
            targets=[ast.Name(id="cxt", ctx=ast.Store())],
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Attribute(
                        value=ast.Name(id="_tc_autograph", ctx=ast.Load()),
                        attr="context",
                        ctx=ast.Load(),
                    ),
                    attr="_require_context",
                    ctx=ast.Load(),
                ),
                args=[],
                keywords=[],
            ),
        )
        alias_stmt = ast.Assign(
            targets=[ast.Name(id="_tc_cxt", ctx=ast.Store())],
            value=ast.Name(id="cxt", ctx=ast.Load()),
        )
        return [import_stmt, ctx_stmt, alias_stmt]

    def _lower_stmt(self, stmt: ast.stmt) -> list[ast.stmt]:
        if isinstance(stmt, ast.Assign):
            return self._lower_assign(stmt)
        if isinstance(stmt, ast.AugAssign):
            return self._lower_augassign(stmt)
        if isinstance(stmt, ast.Return):
            return [self._lower_return(stmt)]
        if isinstance(stmt, ast.If):
            return self._lower_if(stmt)
        if isinstance(stmt, ast.While):
            return self._lower_while(stmt)
        if isinstance(stmt, ast.For):
            return self._lower_for(stmt)
        if isinstance(stmt, ast.Pass):
            return [stmt]
        if isinstance(stmt, ast.AsyncFor):
            raise AutographControlFlowError("async for is not supported in autograph mode")
        if isinstance(stmt, (ast.With, ast.AsyncWith, ast.Try, ast.Raise)):
            raise AutographControlFlowError(f"unsupported control flow: {type(stmt).__name__}")
        if isinstance(stmt, (ast.Global, ast.Nonlocal)):
            raise AutographControlFlowError(f"unsupported statement: {type(stmt).__name__}")
        if isinstance(stmt, ast.Expr):
            raise AutographSyntaxError("expression statements are not supported in autograph mode")
        raise AutographSyntaxError(f"unsupported statement: {type(stmt).__name__}")

    def _lower_assign(self, stmt: ast.Assign) -> list[ast.stmt]:
        if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Subscript):
            target = stmt.targets[0]
            write = ast.Call(
                func=_autograph_helper("_write_tensor_selection"),
                args=[
                    self._lower_expr(stmt.value),
                    self._lower_expr(target.value),
                    _slice_expression(self._lower_expr(target.slice)),
                ],
                keywords=[],
            )
            return [self._bind_local(self._temp_name("_write_"), write)]

        names, unpack = _assignment_names(stmt)
        for name in names:
            if name not in self._locals:
                self._check_name_binding(name)
        value = self._lower_expr(stmt.value)
        self._locals.update(names)
        if not unpack:
            return [self._bind_local(names[0], value)]

        bindings = self._unpack(names, value, self._name_load)
        return [self._bind_local(name, expr) for name, expr in bindings]

    def _unpack(
        self, names: list[str], value: ast.expr, reference: Callable[[str], ast.expr]
    ) -> list[tuple[str, ast.expr]]:
        source = self._temp_name("_unpack_")
        checked = self._temp_name("_unpack_")
        length = ast.Call(
            func=_autograph_helper("_check_tuple_length"),
            args=[reference(source), ast.Constant(value=len(names))],
            keywords=[],
        )
        bindings = [(source, value), (checked, length)]
        bindings.extend(
            (
                name,
                ast.Subscript(
                    value=reference(source),
                    slice=ast.Constant(value=i),
                    ctx=ast.Load(),
                ),
            )
            for i, name in enumerate(names)
        )
        return bindings

    def _lower_augassign(self, stmt: ast.AugAssign) -> list[ast.stmt]:
        if not isinstance(stmt.target, ast.Name):
            raise AutographAssignmentError("only single-target assignments are supported")
        name = stmt.target.id
        if name not in self._locals:
            self._check_name_binding(name)
        left = self._name_load(name)
        right = self._lower_expr(stmt.value)
        value = ast.BinOp(left=left, op=stmt.op, right=right)
        self._locals.add(name)
        return [self._bind_local(name, value)]

    def _lower_return(self, stmt: ast.Return) -> ast.Return:
        value = self._lower_expr(stmt.value) if stmt.value is not None else ast.Constant(value=None)
        return self._result_return(value)

    def _result_return(self, value: ast.expr) -> ast.Return:
        return ast.Return(
            value=ast.Call(
                func=ast.Attribute(value=ast.Name(id="cxt", ctx=ast.Load()), attr="result", ctx=ast.Load()),
                args=[value],
                keywords=[],
            )
        )

    def _lower_if(self, stmt: ast.If) -> list[ast.stmt]:
        if _is_return_branch(stmt.body) and (
            _is_return_branch(stmt.orelse)
            or (len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If))
        ):
            return [self._result_return(self._lower_expr(_return_expression(stmt)))]

        allowed = {*self._params, *self._locals}
        branch = self._lower_if_map(stmt, allowed, allowed)
        temp_name = self._temp_name("_if_map_")
        out = [self._bind_local(temp_name, branch.map_expr)]
        for name in branch.names:
            if name not in self._locals:
                self._check_name_binding(name)
                self._locals.add(name)
            out.append(
                self._bind_local(
                    name,
                    ast.Subscript(
                        value=ast.Name(id=temp_name, ctx=ast.Load()),
                        slice=ast.Constant(value=name),
                        ctx=ast.Load(),
                    ),
                )
            )
        return out

    def _lower_if_map(
        self, stmt: ast.If, allowed: set[str], captures: set[str]
    ) -> _IfAssignments:
        if _contains_disallowed_control(stmt.body):
            raise AutographControlFlowError("nested control flow is not supported in if branches")
        if not (len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If)) and _contains_disallowed_control(
            stmt.orelse
        ):
            raise AutographControlFlowError("nested control flow is not supported in if branches")

        cond_expr = self._capture_locals(self._lower_expr(stmt.test, allowed), captures)
        then_form, then_names = self._collect_if_branch_form(stmt.body, allowed, captures)

        if not stmt.orelse:
            # No-else assignment sugar keeps existing bindings unchanged.
            missing = [name for name in then_names if name not in allowed]
            if missing:
                missing_str = ", ".join(sorted(missing))
                raise AutographAssignmentError(
                    f"if without else may only assign previously bound names: {missing_str}"
                )
            else_form = [(name, self._capture_locals(_id_call(name), captures)) for name in then_names]
            else_names = list(then_names)
        elif len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
            nested = self._lower_if_map(stmt.orelse[0], allowed, captures)
            else_names = nested.names
            else_form = self._if_map_to_form(nested, set(allowed))
        else:
            else_form, else_names = self._collect_if_branch_form(stmt.orelse, allowed, captures)

        if set(then_names) != set(else_names):
            raise AutographAssignmentError("if branches must assign the same set of names")

        then_form.append((self._temp_name("_result_"), _dict_expr(_id_map(then_names))))
        else_form.append((self._temp_name("_result_"), _dict_expr(_id_map(else_names))))
        then_op = self._opdef_post(then_form)
        else_op = self._opdef_post(else_form)
        map_expr = self._tc_cond_op(cond_expr, then_op, else_op)
        return _IfAssignments(map_expr, then_names)

    def _collect_if_branch_form(
        self, stmts: list[ast.stmt], allowed: set[str], captures: set[str]
    ) -> tuple[list[tuple[str, ast.expr]], list[str]]:
        if not stmts:
            raise AutographAssignmentError("if branches must assign at least one name")
        form: list[tuple[str, ast.expr]] = []
        names: list[str] = []
        bound = set(allowed)

        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                targets, unpack = _assignment_names(stmt)
                for name in targets:
                    if name in names:
                        raise AutographAssignmentError(f"duplicate assignment to {name} in branch")
                value = self._capture_locals(
                    self._lower_expr(stmt.value, bound), captures - set(names)
                )
                if unpack:
                    form.extend(self._unpack(targets, value, _id_call))
                else:
                    form.append((targets[0], value))
                names.extend(targets)
                bound.update(targets)
                continue
            if isinstance(stmt, ast.If):
                nested = self._lower_if_map(stmt, bound, captures - set(names))
                form.extend(self._if_map_to_form(nested, bound, names))
                continue
            raise AutographAssignmentError("if assignment branches must contain only assignments or if statements")

        return form, names

    def _if_map_to_form(
        self,
        branch: _IfAssignments,
        bound: set[str],
        assigned: list[str] | None = None,
    ) -> list[tuple[str, ast.expr]]:
        if assigned is None:
            assigned = []
        form: list[tuple[str, ast.expr]] = []
        temp_name = self._temp_name("_if_map_")
        form.append((temp_name, branch.map_expr))
        bound.add(temp_name)
        for name in branch.names:
            if name in assigned:
                raise AutographAssignmentError(f"duplicate assignment to {name} in branch")
            form.append(
                (
                    name,
                    ast.Subscript(
                        value=_id_call(temp_name),
                        slice=ast.Constant(value=name),
                        ctx=ast.Load(),
                    ),
                )
            )
            assigned.append(name)
            bound.add(name)
        return form

    def _lower_while(self, stmt: ast.While) -> list[ast.stmt]:
        if stmt.orelse:
            raise AutographControlFlowError("while-else is not supported in autograph mode")
        if not stmt.body:
            raise AutographControlFlowError("while body must not be empty")

        if isinstance(stmt.test, ast.Constant) and stmt.test.value is True:
            raise AutographControlFlowError("while condition is always true")

        assignments: list[ast.Assign] = []
        for item in stmt.body:
            if isinstance(item, ast.Assign):
                if len(item.targets) != 1 or not isinstance(item.targets[0], ast.Name):
                    raise AutographAssignmentError("while body assignment must target a single name")
                assignments.append(item)
            elif not isinstance(item, ast.If):
                raise AutographControlFlowError("while body must contain only assignments or if statements")

        state_name = _find_while_state(assignments, self._locals)
        if state_name is None:
            raise AutographAssignmentError("while body must update a previously bound state variable")
        if not isinstance(stmt.body[-1], ast.Assign) or stmt.body[-1].targets[0].id != state_name:
            raise AutographAssignmentError("while state update must be the final statement in the loop body")

        next_state_name = self._temp_name(f"{state_name}_next_")
        allowed = self._params | self._locals
        captures = allowed - {state_name}
        state_ref = {
            state_name: ast.Call(
                func=_autograph_helper("_loop_state"), args=[self._name_load(state_name)], keywords=[]
            )
        }
        cond_expr = self._capture_locals(self._lower_expr(stmt.test, allowed), captures)
        cond_expr = _replace_local_refs(cond_expr, state_ref)
        cond_op = self._opdef_post([(self._temp_name("_result_"), cond_expr)])

        temp_names: set[str] = set()
        step_form: list[tuple[str, ast.expr]] = []
        for item in stmt.body:
            if isinstance(item, ast.Assign):
                name = item.targets[0].id
                expr = self._lower_expr(item.value, allowed | temp_names)
                assigns = [(next_state_name if name == state_name else name, expr)]
            else:
                assigns = self._lower_loop_if_assignments(item, allowed | temp_names)

            for name, expr in assigns:
                if name == state_name:
                    raise AutographAssignmentError("while body may not assign state inside a conditional")
                if name in temp_names:
                    raise AutographAssignmentError(f"duplicate assignment to {name} in while body")
                if name in _RESERVED_NAMES or name in captures:
                    raise AutographNameError(f"namespace collision: {name}")
                temp_names.add(name)
                step_form.append((name, expr))

        step_op = self._opdef_post([
            (name, _replace_local_refs(self._capture_locals(expr, captures), state_ref))
            for name, expr in step_form
        ])
        while_call = ast.Call(
            func=ast.Attribute(
                value=ast.Attribute(value=ast.Name(id="_tc_autograph", ctx=ast.Load()), attr="state", ctx=ast.Load()),
                attr="while_loop",
                ctx=ast.Load(),
            ),
            args=[cond_op, step_op, self._name_load(state_name)],
            keywords=[],
        )
        return [self._bind_local(state_name, while_call)]

    def _lower_for(self, stmt: ast.For) -> list[ast.stmt]:
        if stmt.orelse:
            raise AutographControlFlowError("for-else is not supported in autograph mode")
        if not isinstance(stmt.target, ast.Name):
            raise AutographAssignmentError("for loop target must be a single name")
        item_name = stmt.target.id
        self._check_name_binding(item_name)

        items_expr = self._lower_expr(stmt.iter)
        op = self._opdef_post(self._lower_for_body(stmt.body, item_name))
        op = _replace_local_refs(op, {item_name: self._name_load(item_name)})
        for_each_call = ast.Call(
            func=_autograph_helper("_for_each"),
            args=[items_expr, ast.Constant(value=item_name), _lambda(item_name, op)],
            keywords=[],
        )
        tmp_name = self._temp_name("_tmp_for_each")
        return [self._bind_local(tmp_name, self._capture_locals(for_each_call))]

    def _check_name_binding(self, name: str) -> None:
        if name in _RESERVED_NAMES:
            raise AutographNameError(f"name {name} is reserved in autograph mode")
        if name in self._params:
            raise AutographNameError(f"namespace collision: {name}")
        if name in self._locals:
            raise AutographNameError(f"duplicate assignment to {name}")

    def _lower_expr(self, expr: ast.expr, bindings: set[str] | None = None) -> ast.expr:
        self._bindings = bindings
        return self.visit(expr)

    def visit_Name(self, node: ast.Name):
        if self._bindings is not None:
            if node.id in self._bindings:
                return _id_call(node.id)
        elif node.id in self._params or node.id in self._locals:
            return node
        if node.id == "self" or node.id in _ALLOWED_GLOBALS:
            return node
        raise AutographNameError(f"unsupported name {node.id} in autograph expression")

    def visit_Call(self, node):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "len"
            and len(node.args) == 1
            and not node.keywords
        ):
            return ast.Call(
                func=ast.Attribute(value=self.visit(node.args[0]), attr="len", ctx=ast.Load()),
                args=[],
                keywords=[],
            )
        return self.generic_visit(node)

    def visit_IfExp(self, node):
        return self._tc_cond(self.visit(node.test), self.visit(node.body), self.visit(node.orelse))

    def generic_visit(self, node):
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            raise AutographSyntaxError("comprehensions are not supported in autograph mode")
        if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom)):
            raise AutographSyntaxError("async/yield expressions are not supported in autograph mode")
        if isinstance(node, (ast.BoolOp, ast.Not, ast.Is, ast.IsNot, ast.In, ast.NotIn)) or (
            isinstance(node, ast.Compare) and len(node.ops) > 1
        ):
            raise AutographControlFlowError("unsupported Python truth test; use a conditional expression")
        return super().generic_visit(node)

    def _name_load(self, name: str) -> ast.expr:
        return ast.Name(id=name, ctx=ast.Load())

    def _bind_local(self, name: str, value: ast.expr) -> ast.Assign:
        return ast.Assign(
            targets=[ast.Name(id=name, ctx=ast.Store())],
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id="cxt", ctx=ast.Load()),
                    attr="_bind_ordered",
                    ctx=ast.Load(),
                ),
                args=[value],
                keywords=[ast.keyword(arg="prefix", value=ast.Constant(value=f"_{name}"))],
            ),
        )

    def _tc_cond(self, cond: ast.expr, then_expr: ast.expr, else_expr: ast.expr) -> ast.expr:
        then_op = self._opdef_post([(self._temp_name("_result_"), then_expr)])
        else_op = self._opdef_post([(self._temp_name("_result_"), else_expr)])
        return self._tc_cond_op(cond, then_op, else_op)

    def _tc_cond_op(self, cond: ast.expr, then_op: ast.expr, else_op: ast.expr) -> ast.expr:
        if isinstance(cond, ast.Constant) and isinstance(cond.value, bool):
            cond = ast.Call(
                func=ast.Attribute(value=self._name_load("_tc_cxt"), attr="bind_auto", ctx=ast.Load()),
                args=[cond],
                keywords=[],
            )
        return ast.Call(
            func=ast.Attribute(
                value=ast.Attribute(value=ast.Name(id="_tc_autograph", ctx=ast.Load()), attr="state", ctx=ast.Load()),
                attr="cond",
                ctx=ast.Load(),
            ),
            args=[cond, then_op, else_op],
            keywords=[],
        )

    def _lower_for_body(
        self, body: list[ast.stmt], item_name: str
    ) -> list[tuple[str, ast.expr]]:
        if not body:
            raise AutographAssignmentError("for loop body must not be empty")

        temp_names: list[str] = []
        form_items: list[tuple[str, ast.expr]] = []
        allowed = {item_name, *self._params, *self._locals}

        for stmt in body:
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    raise AutographAssignmentError("for loop body assignment must target a single name")
                name = stmt.targets[0].id
                if name == item_name:
                    raise AutographAssignmentError("for loop body must not assign to the loop item")
                if name in temp_names:
                    raise AutographAssignmentError(f"duplicate assignment to {name} in for body")
                if name in self._locals or name in self._params or name in _RESERVED_NAMES:
                    raise AutographNameError(f"namespace collision: {name}")
                expr = self._lower_expr(stmt.value, allowed | set(temp_names))
                temp_names.append(name)
                form_items.append((name, expr))
                continue

            if isinstance(stmt, ast.If):
                assigns = self._lower_loop_if_assignments(stmt, allowed | set(temp_names))
                for name, expr in assigns:
                    if name == item_name:
                        raise AutographAssignmentError("for loop body must not assign to the loop item")
                    if name in temp_names:
                        raise AutographAssignmentError(f"duplicate assignment to {name} in for body")
                    if name in self._locals or name in self._params or name in _RESERVED_NAMES:
                        raise AutographNameError(f"namespace collision: {name}")
                    temp_names.append(name)
                    form_items.append((name, expr))
                continue

            raise AutographControlFlowError("for loop body must contain only assignments or if statements")

        return form_items

    def _temp_name(self, prefix: str) -> str:
        name = f"{prefix}{self._temp_counter}"
        self._temp_counter += 1
        if name in self._source_names or name in self._params or name in _RESERVED_NAMES:
            return self._temp_name(prefix)
        return name

    def _opdef_post(self, items: list[tuple[str, ast.expr]]) -> ast.Call:
        # Python reassignment is converted to immutable SSA providers before
        # these generated names become TinyChain IR.
        replacements: dict[str, ast.expr] = {}
        rewritten = []
        for name, expr in items:
            if name in replacements:
                raise AutographAssignmentError(f"duplicate provider {name} in operation")
            actual = self._temp_name(f"_{name}_") if name in self._source_names else name
            rewritten.append((actual, _replace_local_refs(expr, replacements)))
            replacements[name] = ast.Attribute(value=self._name_load("_tc_cxt"), attr=actual, ctx=ast.Load())
        return _opdef_post(rewritten)

    def _capture_locals(self, expr: ast.expr, names: set[str] | None = None) -> ast.expr:
        # Capture the actual SSA references held by Python locals. Nested
        # operation providers retain their own lexical names.
        names = self._locals | self._params if names is None else names
        replacements = {name: ast.Name(id=name, ctx=ast.Load()) for name in names}
        return _replace_local_refs(expr, replacements)

    def _lower_loop_if_assignments(
        self, stmt: ast.If, allowed: set[str]
    ) -> list[tuple[str, ast.expr]]:
        branch = self._lower_if_map(stmt, allowed, set())
        return self._if_map_to_form(branch, set(allowed))


def _assignment_names(stmt: ast.Assign) -> tuple[list[str], bool]:
    if len(stmt.targets) != 1:
        raise AutographAssignmentError("only single-target assignments are supported")

    target = stmt.targets[0]
    if isinstance(target, ast.Name):
        return [target.id], False
    if not isinstance(target, (ast.Tuple, ast.List)) or any(
        not isinstance(item, ast.Name) for item in target.elts
    ):
        raise AutographAssignmentError("assignment requires a name or a flat tuple or list of names")

    names = [item.id for item in target.elts]
    if len(set(names)) != len(names):
        raise AutographAssignmentError("unpacking requires distinct destination names")
    return names, True


def _slice_expression(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.Slice):
        fields = (node.lower, node.upper, node.step)
        return ast.Call(
            func=_autograph_helper("_slice"),
            args=[field if field is not None else ast.Constant(value=None) for field in fields],
            keywords=[],
        )
    if isinstance(node, ast.Tuple):
        return ast.Tuple(elts=[_slice_expression(axis) for axis in node.elts], ctx=ast.Load())
    return node


def _write_tensor_selection(value, tensor, bounds):
    from .collection.tensor import Tensor

    if not isinstance(tensor, Tensor):
        raise AutographAssignmentError("indexed assignment requires a Tensor")
    return tensor._write_selection(bounds, value)


def _autograph_helper(name: str) -> ast.Attribute:
    return ast.Attribute(
        value=ast.Attribute(value=ast.Name(id="_tc_autograph", ctx=ast.Load()), attr="_autograph", ctx=ast.Load()),
        attr=name,
        ctx=ast.Load(),
    )


def _check_tuple_length(value, expected: int):
    from .state.scalar import Number

    return value._post("len", {"expected": expected}, rtype=Number)


def _is_return_branch(stmts: list[ast.stmt]) -> bool:
    return len(stmts) == 1 and isinstance(stmts[0], ast.Return)


def _return_expression(stmt: ast.stmt) -> ast.expr:
    if isinstance(stmt, ast.Return):
        return stmt.value if stmt.value is not None else ast.Constant(value=None)
    if isinstance(stmt, ast.If) and _is_return_branch(stmt.body) and len(stmt.orelse) == 1:
        return ast.IfExp(stmt.test, _return_expression(stmt.body[0]), _return_expression(stmt.orelse[0]))
    raise AutographSyntaxError("if return branch must contain a single return statement")


def _contains_disallowed_control(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith)):
            return True
        if isinstance(stmt, ast.If):
            if _contains_disallowed_control(stmt.body) or _contains_disallowed_control(stmt.orelse):
                return True
    return False


def _dict_expr(items: dict[str, ast.expr]) -> ast.Dict:
    keys: list[ast.expr] = []
    values: list[ast.expr] = []
    for name in sorted(items.keys()):
        keys.append(ast.Constant(value=name))
        values.append(items[name])
    return ast.Dict(keys=keys, values=values)


def _id_map(names: list[str]) -> dict[str, ast.expr]:
    return {name: _id_call(name) for name in names}


def _id_call(name: str) -> ast.Call:
    return ast.Call(
        func=ast.Attribute(
            value=ast.Attribute(value=ast.Name(id="_tc_autograph", ctx=ast.Load()), attr="state", ctx=ast.Load()),
            attr="id",
            ctx=ast.Load(),
        ),
        args=[ast.Constant(value=name)],
        keywords=[],
    )


def _replace_local_refs(expr: ast.expr, replacements: dict[str, ast.expr]) -> ast.expr:
    """Resolve generated source-name references. Bound providers already have unique names."""

    class _LocalRefRenamer(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            node = self.generic_visit(node)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "id"
                and isinstance(node.func.value, ast.Attribute)
                and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "_tc_autograph"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value in replacements
            ):
                return copy.deepcopy(replacements[node.args[0].value])
            return node

    return _LocalRefRenamer().visit(expr)


def _lambda(name: str, body: ast.expr) -> ast.Lambda:
    return ast.Lambda(
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=name)], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=body,
    )


def _loop_state(initial):
    from .state import scalar_for_hint

    return scalar_for_hint("state", initial._operation_result_type())


def _for_each(items, name, build_op):
    from .state import autobox, for_each, scalar_for_hint
    from .state.scalar import Symbol

    items = autobox(items)
    hint = getattr(items, "_iteration_type", Symbol)
    return for_each(items, item_name=name, op=build_op(scalar_for_hint(name, hint)))


def _opdef_post(items: list[tuple[str, ast.expr]]) -> ast.Call:
    item_lambdas = [
        _lambda("_tc_cxt", ast.Tuple(elts=[ast.Constant(value=name), expr], ctx=ast.Load()))
        for name, expr in items
    ]
    return ast.Call(
        func=_autograph_helper("_autograph_opdef_post"),
        args=[ast.List(elts=item_lambdas, ctx=ast.Load())],
        keywords=[],
    )


def _autograph_opdef_post(item_fns):
    from .context import scoped_context
    from .state import PostOpDef

    with scoped_context() as cxt:
        for item_fn in item_fns:
            name, value = item_fn(cxt)
            cxt._bind_ordered(value, name=name)
        return PostOpDef(cxt.form())


def _find_while_state(assignments: list[ast.Assign], locals_before: set[str]) -> str | None:
    candidates = []
    for assign in assignments:
        name = assign.targets[0].id
        if name in locals_before:
            candidates.append(name)
    if len(candidates) != 1:
        return None
    return candidates[0]
