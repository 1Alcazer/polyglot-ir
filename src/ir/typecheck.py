"""Strict bidirectional typechecker and mutability analyzer for Polyglot-IR."""

from __future__ import annotations

from dataclasses import replace

from ir.errors import TypeCheckError, UnsupportedFeatureError
from ir.nodes import (
    BOOL_TYPE,
    FLOAT_TYPE,
    INT_TYPE,
    STR_TYPE,
    VOID_TYPE,
    AssignStmt,
    AugAssignStmt,
    BinOp,
    BinOpKind,
    BoolLit,
    BreakStmt,
    BuiltinExpr,
    BuiltinKind,
    CallExpr,
    ContinueStmt,
    Expr,
    ExprStmt,
    FieldAccess,
    FieldLValue,
    FloatLit,
    ForEachStmt,
    ForRangeStmt,
    FuncDef,
    IfStmt,
    IndexAccess,
    IndexLValue,
    IntLit,
    IRType,
    ListLit,
    ListType,
    LValue,
    MapLit,
    MapType,
    Param,
    ParamMode,
    PrintStmt,
    Program,
    ReturnStmt,
    Stmt,
    StrLit,
    StructDef,
    StructLit,
    StructType,
    UnaryOp,
    UnaryOpKind,
    VarDecl,
    VarExpr,
    VarLValue,
    WhileStmt,
    lvalue_root_name,
)


def _promote_to_float(expr: Expr) -> Expr:
    if expr.ty == FLOAT_TYPE:
        return expr
    wrapped = BuiltinExpr(BuiltinKind.TO_FLOAT, [expr], span=expr.span)
    wrapped.ty = FLOAT_TYPE
    return wrapped


class TypeChecker:
    """Validates and resolves all types in an IR Program."""

    def __init__(self, program: Program, infer_inout: bool = True) -> None:
        self.program = program
        self.infer_inout = infer_inout
        self.structs: dict[str, StructDef] = {}
        self.funcs: dict[str, FuncDef] = {}
        self.scopes: list[dict[str, tuple[IRType, bool]]] = []  # var -> (type, mutable)
        self.loop_depth = 0
        self.active_iterables: list[str] = []
        self.current_return: IRType = VOID_TYPE
        self.current_func: FuncDef | None = None

    def check(self) -> Program:
        # 1. Register structs
        for s in self.program.structs:
            if s.name in self.structs:
                raise TypeCheckError(f"Duplicate struct '{s.name}'", s.span)
            seen_fields: set[str] = set()
            for f in s.fields:
                if f.name in seen_fields:
                    raise TypeCheckError(f"Duplicate field '{f.name}' in struct '{s.name}'", f.span or s.span)
                seen_fields.add(f.name)
            self.structs[s.name] = s

        # Validate struct field types (detect non-existent types and direct cycles)
        for s in self.program.structs:
            for f in s.fields:
                self._validate_type(f.ty, f.span or s.span)
        self._check_struct_cycles()

        # 2. Register functions
        for fn in self.program.functions:
            if fn.name in self.funcs:
                raise TypeCheckError(f"Duplicate function '{fn.name}'", fn.span)
            seen_params: set[str] = set()
            for p in fn.params:
                if p.name in seen_params:
                    raise TypeCheckError(f"Duplicate parameter '{p.name}' in function '{fn.name}'", p.span or fn.span)
                seen_params.add(p.name)
                self._validate_type(p.ty, p.span or fn.span)
                if p.mode == ParamMode.INOUT and not p.ty.is_compound():
                    raise UnsupportedFeatureError(
                        f"INOUT parameter '{p.name}' in '{fn.name}' has primitive type {p.ty}; "
                        f"only compound types (list, map, struct) support inout mutation across all 5 languages",
                        p.span or fn.span,
                    )
            self._validate_type(fn.return_type, fn.span)
            self.funcs[fn.name] = fn

        if "main" not in self.funcs:
            raise TypeCheckError("Program must define a 'main' function")
        main_fn = self.funcs["main"]
        if main_fn.params:
            raise TypeCheckError("'main' function must not take parameters", main_fn.span)
        if main_fn.return_type not in (VOID_TYPE, INT_TYPE):
            raise TypeCheckError(f"'main' must return void or int, got {main_fn.return_type}", main_fn.span)

        # 3. Fixed-point INOUT inference if enabled
        if self.infer_inout:
            self._infer_inout_params()

        # 4. Typecheck every function body
        for fn in self.program.functions:
            self._check_func(fn)

        return self.program

    def _validate_type(self, ty: IRType, span) -> None:
        if isinstance(ty, StructType):
            if ty.name not in self.structs:
                raise TypeCheckError(f"Unknown struct type '{ty.name}'", span)
        elif isinstance(ty, ListType):
            if ty.elem == VOID_TYPE:
                raise TypeCheckError("List element type cannot be void", span)
            self._validate_type(ty.elem, span)
        elif isinstance(ty, MapType):
            if not ty.key.is_valid_map_key():
                raise TypeCheckError(
                    f"Map key type must be int, str, or bool (got {ty.key})", span
                )
            if ty.val == VOID_TYPE:
                raise TypeCheckError("Map value type cannot be void", span)
            self._validate_type(ty.val, span)

    def _check_struct_cycles(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(name: str, span) -> None:
            if name in visited:
                return
            if name in visiting:
                raise TypeCheckError(f"Recursive struct cycle involving '{name}' is not supported", span)
            visiting.add(name)
            s = self.structs[name]
            for f in s.fields:
                for dep in self._struct_deps(f.ty):
                    dfs(dep, f.span or s.span)
            visiting.remove(name)
            visited.add(name)

        for s in self.program.structs:
            dfs(s.name, s.span)

    def _struct_deps(self, ty: IRType) -> list[str]:
        if isinstance(ty, StructType):
            return [ty.name]
        if isinstance(ty, ListType):
            return self._struct_deps(ty.elem)
        if isinstance(ty, MapType):
            return self._struct_deps(ty.key) + self._struct_deps(ty.val)
        return []

    def _infer_inout_params(self) -> None:
        changed = True
        while changed:
            changed = False
            for fn in self.program.functions:
                param_map = {p.name: i for i, p in enumerate(fn.params)}
                mutated = self._collect_mutated_vars(fn.body)
                for pname, idx in param_map.items():
                    p = fn.params[idx]
                    if p.mode == ParamMode.IN and pname in mutated and p.ty.is_compound():
                        fn.params[idx] = replace(p, mode=ParamMode.INOUT)
                        changed = True

    def _collect_mutated_vars(self, stmts: list[Stmt]) -> set[str]:
        mutated: set[str] = set()
        for st in stmts:
            if isinstance(st, AssignStmt):
                if not isinstance(st.target, VarLValue):
                    mutated.add(lvalue_root_name(st.target))
                mutated.update(self._collect_mutated_in_expr(st.value))
            elif isinstance(st, AugAssignStmt):
                if not isinstance(st.target, VarLValue):
                    mutated.add(lvalue_root_name(st.target))
                mutated.update(self._collect_mutated_in_expr(st.value))
            elif isinstance(st, VarDecl):
                mutated.update(self._collect_mutated_in_expr(st.init))
            elif isinstance(st, IfStmt):
                mutated.update(self._collect_mutated_vars(st.then_body))
                mutated.update(self._collect_mutated_vars(st.else_body))
            elif isinstance(st, (WhileStmt, ForRangeStmt, ForEachStmt)):
                mutated.update(self._collect_mutated_vars(st.body))
            elif isinstance(st, ReturnStmt) and st.value is not None:
                mutated.update(self._collect_mutated_in_expr(st.value))
            elif isinstance(st, ExprStmt):
                mutated.update(self._collect_mutated_in_expr(st.expr))
            elif isinstance(st, PrintStmt):
                for a in st.args:
                    mutated.update(self._collect_mutated_in_expr(a))
        return mutated

    def _collect_mutated_in_expr(self, expr: Expr) -> set[str]:
        mutated: set[str] = set()
        if isinstance(expr, BuiltinExpr):
            if expr.op in (BuiltinKind.LIST_PUSH, BuiltinKind.LIST_POP, BuiltinKind.MAP_REMOVE):
                if expr.args and isinstance(expr.args[0], VarExpr):
                    mutated.add(expr.args[0].name)
            for a in expr.args:
                mutated.update(self._collect_mutated_in_expr(a))
        elif isinstance(expr, CallExpr):
            callee = self.funcs.get(expr.func)
            if callee is not None:
                for p, arg in zip(callee.params, expr.args):
                    if p.mode == ParamMode.INOUT and isinstance(arg, VarExpr):
                        mutated.add(arg.name)
            for a in expr.args:
                mutated.update(self._collect_mutated_in_expr(a))
        elif isinstance(expr, ListLit):
            for e in expr.elems:
                mutated.update(self._collect_mutated_in_expr(e))
        elif isinstance(expr, MapLit):
            for k, v in expr.entries:
                mutated.update(self._collect_mutated_in_expr(k))
                mutated.update(self._collect_mutated_in_expr(v))
        elif isinstance(expr, StructLit):
            for _, v in expr.fields:
                mutated.update(self._collect_mutated_in_expr(v))
        elif isinstance(expr, (FieldAccess, UnaryOp)):
            inner = expr.obj if isinstance(expr, FieldAccess) else expr.operand
            mutated.update(self._collect_mutated_in_expr(inner))
        elif isinstance(expr, IndexAccess):
            mutated.update(self._collect_mutated_in_expr(expr.obj))
            mutated.update(self._collect_mutated_in_expr(expr.index))
        elif isinstance(expr, BinOp):
            mutated.update(self._collect_mutated_in_expr(expr.left))
            mutated.update(self._collect_mutated_in_expr(expr.right))
        return mutated

    def _push_scope(self) -> None:
        self.scopes.append({})

    def _pop_scope(self) -> None:
        self.scopes.pop()

    def _declare(self, name: str, ty: IRType, mutable: bool, span) -> None:
        if name in self.scopes[-1]:
            raise TypeCheckError(f"Variable '{name}' already declared in current scope", span)
        self.scopes[-1][name] = (ty, mutable)

    def _lookup(self, name: str, span) -> tuple[IRType, bool]:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        raise TypeCheckError(f"Undefined variable '{name}'", span)

    def _check_func(self, fn: FuncDef) -> None:
        self.current_func = fn
        self.current_return = fn.return_type
        self.scopes = [{}]
        for p in fn.params:
            mutable = p.mode == ParamMode.INOUT or not p.ty.is_compound()
            # In IR, local copies / IN compound params are not mutated unless INOUT,
            # wait: a local reassignment `p = new_val` is allowed if treated as local copy,
            # while mutating `p.field = ...` or `push(p, ...)` requires INOUT.
            # Keep track of mutability cleanly:
            self._declare(p.name, p.ty, mutable=(p.mode == ParamMode.INOUT), span=p.span or fn.span)

        self._check_block(fn.body)
        if fn.return_type != VOID_TYPE and not self._guarantees_return(fn.body):
            raise TypeCheckError(
                f"Function '{fn.name}' returning {fn.return_type} does not return on all paths",
                fn.span,
            )
        self.current_func = None

    def _guarantees_return(self, stmts: list[Stmt]) -> bool:
        for st in stmts:
            if isinstance(st, ReturnStmt):
                return True
            if isinstance(st, IfStmt):
                if st.else_body and self._guarantees_return(st.then_body) and self._guarantees_return(st.else_body):
                    return True
        return False

    def _check_block(self, stmts: list[Stmt]) -> None:
        for st in stmts:
            self._check_stmt(st)

    def _check_stmt(self, st: Stmt) -> None:
        if isinstance(st, VarDecl):
            if st.ty is not None:
                self._validate_type(st.ty, st.span)
            inferred = self._check_expr(st.init, expected=st.ty)
            if st.ty is None:
                if inferred == VOID_TYPE:
                    raise TypeCheckError(f"Cannot infer void type for variable '{st.name}'", st.span)
                st.ty = inferred
            elif inferred != st.ty:
                if st.ty == FLOAT_TYPE and inferred == INT_TYPE:
                    st.init = _promote_to_float(st.init)
                else:
                    raise TypeCheckError(
                        f"Type mismatch in declaration of '{st.name}': expected {st.ty}, got {inferred}",
                        st.span,
                    )
            self._declare(st.name, st.ty, st.mutable, st.span)

        elif isinstance(st, AssignStmt):
            target_ty, is_mut = self._check_lvalue(st.target)
            root = lvalue_root_name(st.target)
            if root in self.active_iterables and not isinstance(st.target, VarLValue):
                raise TypeCheckError(f"Cannot mutate collection '{root}' while iterating over it", st.span)
            if not is_mut and not isinstance(st.target, VarLValue):
                raise TypeCheckError(
                    f"Cannot mutate read-only parameter '{root}'; mark it inout or clone it",
                    st.span,
                )
            val_ty = self._check_expr(st.value, expected=target_ty)
            if val_ty != target_ty:
                if target_ty == FLOAT_TYPE and val_ty == INT_TYPE:
                    st.value = _promote_to_float(st.value)
                else:
                    raise TypeCheckError(
                        f"Cannot assign {val_ty} to target of type {target_ty}", st.span
                    )

        elif isinstance(st, AugAssignStmt):
            target_ty, is_mut = self._check_lvalue(st.target)
            root = lvalue_root_name(st.target)
            if root in self.active_iterables and not isinstance(st.target, VarLValue):
                raise TypeCheckError(f"Cannot mutate collection '{root}' while iterating over it", st.span)
            if not is_mut and not isinstance(st.target, VarLValue):
                raise TypeCheckError(f"Cannot mutate read-only parameter '{root}'", st.span)
            val_ty = self._check_expr(st.value, expected=target_ty)
            if st.op == BinOpKind.ADD and target_ty == STR_TYPE and val_ty == STR_TYPE:
                return
            if not target_ty.is_numeric() or not val_ty.is_numeric():
                raise TypeCheckError(
                    f"Augmented operator '{st.op.value}=' invalid for {target_ty} and {val_ty}", st.span
                )
            if target_ty == INT_TYPE and val_ty == FLOAT_TYPE:
                raise TypeCheckError(f"Cannot augmented-assign float into int target", st.span)
            if target_ty == FLOAT_TYPE and val_ty == INT_TYPE:
                st.value = _promote_to_float(st.value)

        elif isinstance(st, IfStmt):
            cond_ty = self._check_expr(st.cond, expected=BOOL_TYPE)
            if cond_ty != BOOL_TYPE:
                raise TypeCheckError(f"if condition must be bool, got {cond_ty}", st.cond.span or st.span)
            self._push_scope()
            self._check_block(st.then_body)
            self._pop_scope()
            if st.else_body:
                self._push_scope()
                self._check_block(st.else_body)
                self._pop_scope()

        elif isinstance(st, WhileStmt):
            cond_ty = self._check_expr(st.cond, expected=BOOL_TYPE)
            if cond_ty != BOOL_TYPE:
                raise TypeCheckError(f"while condition must be bool, got {cond_ty}", st.cond.span or st.span)
            self.loop_depth += 1
            self._push_scope()
            self._check_block(st.body)
            self._pop_scope()
            self.loop_depth -= 1

        elif isinstance(st, ForRangeStmt):
            s_ty = self._check_expr(st.start, expected=INT_TYPE)
            e_ty = self._check_expr(st.end, expected=INT_TYPE)
            if s_ty != INT_TYPE or e_ty != INT_TYPE:
                raise TypeCheckError(f"for-range bounds must be int, got {s_ty} and {e_ty}", st.span)
            if st.step is not None:
                step_ty = self._check_expr(st.step, expected=INT_TYPE)
                if step_ty != INT_TYPE:
                    raise TypeCheckError(f"for-range step must be int, got {step_ty}", st.span)
            self.loop_depth += 1
            self._push_scope()
            self._declare(st.var, INT_TYPE, mutable=False, span=st.span)
            self._check_block(st.body)
            self._pop_scope()
            self.loop_depth -= 1

        elif isinstance(st, ForEachStmt):
            iter_ty = self._check_expr(st.iterable)
            iter_root = st.iterable.name if isinstance(st.iterable, VarExpr) else None
            self.loop_depth += 1
            if iter_root:
                self.active_iterables.append(iter_root)
            self._push_scope()
            if isinstance(iter_ty, ListType):
                if st.key_var is not None:
                    raise TypeCheckError("Cannot unpack key, value when iterating over a list", st.span)
                self._declare(st.var, iter_ty.elem, mutable=False, span=st.span)
            elif isinstance(iter_ty, MapType):
                if st.key_var is not None:
                    self._declare(st.key_var, iter_ty.key, mutable=False, span=st.span)
                    self._declare(st.var, iter_ty.val, mutable=False, span=st.span)
                else:
                    self._declare(st.var, iter_ty.key, mutable=False, span=st.span)
            else:
                raise TypeCheckError(f"for-each requires list or map, got {iter_ty}", st.span)
            self._check_block(st.body)
            self._pop_scope()
            if iter_root:
                self.active_iterables.pop()
            self.loop_depth -= 1

        elif isinstance(st, BreakStmt):
            if self.loop_depth == 0:
                raise TypeCheckError("'break' used outside of a loop", st.span)

        elif isinstance(st, ContinueStmt):
            if self.loop_depth == 0:
                raise TypeCheckError("'continue' used outside of a loop", st.span)

        elif isinstance(st, ReturnStmt):
            if self.current_return == VOID_TYPE:
                if st.value is not None:
                    # Allow `return 0` in main() if main was parsed from C/C++
                    if self.current_func and self.current_func.name == "main":
                        vty = self._check_expr(st.value, expected=INT_TYPE)
                        if vty != INT_TYPE:
                            raise TypeCheckError("main return value must be int", st.span)
                    else:
                        raise TypeCheckError("Void function cannot return a value", st.span)
            else:
                if st.value is None:
                    raise TypeCheckError(
                        f"Function returning {self.current_return} must return a value", st.span
                    )
                val_ty = self._check_expr(st.value, expected=self.current_return)
                if val_ty != self.current_return:
                    if self.current_return == FLOAT_TYPE and val_ty == INT_TYPE:
                        st.value = _promote_to_float(st.value)
                    else:
                        raise TypeCheckError(
                            f"Return type mismatch: expected {self.current_return}, got {val_ty}",
                            st.span,
                        )

        elif isinstance(st, ExprStmt):
            self._check_expr(st.expr)

        elif isinstance(st, PrintStmt):
            for arg in st.args:
                aty = self._check_expr(arg)
                if aty == VOID_TYPE:
                    raise TypeCheckError("Cannot print void expression", arg.span or st.span)

        else:
            raise TypeCheckError(f"Unhandled statement node: {type(st).__name__}", getattr(st, "span", None))

    def _check_lvalue(self, lv: LValue) -> tuple[IRType, bool]:
        if isinstance(lv, VarLValue):
            ty, mut = self._lookup(lv.name, lv.span)
            lv.ty = ty
            return ty, mut
        if isinstance(lv, FieldLValue):
            obj_ty, mut = self._check_lvalue(lv.target)
            if not isinstance(obj_ty, StructType):
                raise TypeCheckError(f"Field access on non-struct type {obj_ty}", lv.span)
            sdef = self.structs[obj_ty.name]
            for f in sdef.fields:
                if f.name == lv.field_name:
                    lv.ty = f.ty
                    return f.ty, mut
            raise TypeCheckError(f"Struct '{obj_ty.name}' has no field '{lv.field_name}'", lv.span)
        if isinstance(lv, IndexLValue):
            obj_ty, mut = self._check_lvalue(lv.target)
            if isinstance(obj_ty, ListType):
                idx_ty = self._check_expr(lv.index, expected=INT_TYPE)
                if idx_ty != INT_TYPE:
                    raise TypeCheckError(f"List index must be int, got {idx_ty}", lv.span)
                lv.ty = obj_ty.elem
                return obj_ty.elem, mut
            if isinstance(obj_ty, MapType):
                key_ty = self._check_expr(lv.index, expected=obj_ty.key)
                if key_ty != obj_ty.key:
                    raise TypeCheckError(f"Map key type mismatch: expected {obj_ty.key}, got {key_ty}", lv.span)
                lv.ty = obj_ty.val
                return obj_ty.val, mut
            raise TypeCheckError(f"Index assignment on non-indexable type {obj_ty}", lv.span)
        raise TypeCheckError(f"Unsupported LValue {type(lv).__name__}", lv.span)

    def _check_expr(self, expr: Expr, expected: IRType | None = None) -> IRType:
        if isinstance(expr, IntLit):
            expr.ty = INT_TYPE
            return INT_TYPE
        if isinstance(expr, FloatLit):
            expr.ty = FLOAT_TYPE
            return FLOAT_TYPE
        if isinstance(expr, BoolLit):
            expr.ty = BOOL_TYPE
            return BOOL_TYPE
        if isinstance(expr, StrLit):
            expr.ty = STR_TYPE
            return STR_TYPE
        if isinstance(expr, VarExpr):
            ty, _ = self._lookup(expr.name, expr.span)
            expr.ty = ty
            return ty

        if isinstance(expr, ListLit):
            exp_elem: IRType | None = expr.explicit_elem_type
            if exp_elem is None and isinstance(expected, ListType):
                exp_elem = expected.elem
            if not expr.elems:
                if exp_elem is None:
                    raise TypeCheckError("Cannot infer element type of empty list; add type annotation", expr.span)
                self._validate_type(exp_elem, expr.span)
                expr.ty = ListType(exp_elem)
                return expr.ty
            first_ty = self._check_expr(expr.elems[0], expected=exp_elem)
            elem_ty = exp_elem or first_ty
            for i, el in enumerate(expr.elems):
                el_ty = first_ty if i == 0 else self._check_expr(el, expected=elem_ty)
                if el_ty != elem_ty:
                    if elem_ty == FLOAT_TYPE and el_ty == INT_TYPE:
                        expr.elems[i] = _promote_to_float(el)
                    elif exp_elem is None and elem_ty == INT_TYPE and el_ty == FLOAT_TYPE:
                        elem_ty = FLOAT_TYPE
                        for j in range(i):
                            expr.elems[j] = _promote_to_float(expr.elems[j])
                    else:
                        raise TypeCheckError(
                            f"List elements must have uniform type: expected {elem_ty}, got {el_ty}",
                            el.span or expr.span,
                        )
            expr.ty = ListType(elem_ty)
            return expr.ty

        if isinstance(expr, MapLit):
            exp_k = expr.explicit_key_type
            exp_v = expr.explicit_val_type
            if isinstance(expected, MapType):
                exp_k = exp_k or expected.key
                exp_v = exp_v or expected.val
            if not expr.entries:
                if exp_k is None or exp_v is None:
                    raise TypeCheckError("Cannot infer key/value type of empty map; add type annotation", expr.span)
                res_ty = MapType(exp_k, exp_v)
                self._validate_type(res_ty, expr.span)
                expr.ty = res_ty
                return res_ty
            k0 = self._check_expr(expr.entries[0][0], expected=exp_k)
            v0 = self._check_expr(expr.entries[0][1], expected=exp_v)
            k_ty = exp_k or k0
            v_ty = exp_v or v0
            for idx, (k_expr, v_expr) in enumerate(expr.entries):
                kt = k0 if idx == 0 else self._check_expr(k_expr, expected=k_ty)
                vt = v0 if idx == 0 else self._check_expr(v_expr, expected=v_ty)
                if kt != k_ty:
                    raise TypeCheckError(f"Map key mismatch: expected {k_ty}, got {kt}", k_expr.span or expr.span)
                if vt != v_ty:
                    if v_ty == FLOAT_TYPE and vt == INT_TYPE:
                        expr.entries[idx] = (k_expr, _promote_to_float(v_expr))
                    else:
                        raise TypeCheckError(f"Map value mismatch: expected {v_ty}, got {vt}", v_expr.span or expr.span)
            res_ty = MapType(k_ty, v_ty)
            self._validate_type(res_ty, expr.span)
            expr.ty = res_ty
            return res_ty

        if isinstance(expr, StructLit):
            if expr.struct_name not in self.structs:
                raise TypeCheckError(f"Unknown struct '{expr.struct_name}'", expr.span)
            sdef = self.structs[expr.struct_name]
            expected_fields = {f.name: f.ty for f in sdef.fields}
            provided: dict[str, Expr] = {}
            for fname, fval in expr.fields:
                if fname not in expected_fields:
                    raise TypeCheckError(f"Struct '{sdef.name}' has no field '{fname}'", fval.span or expr.span)
                if fname in provided:
                    raise TypeCheckError(f"Duplicate field '{fname}' in '{sdef.name}' literal", fval.span or expr.span)
                fty = expected_fields[fname]
                actual = self._check_expr(fval, expected=fty)
                if actual != fty:
                    if fty == FLOAT_TYPE and actual == INT_TYPE:
                        fval = _promote_to_float(fval)
                    else:
                        raise TypeCheckError(
                            f"Field '{fname}' of '{sdef.name}' expects {fty}, got {actual}",
                            fval.span or expr.span,
                        )
                provided[fname] = fval
            if len(provided) != len(sdef.fields):
                missing = [f.name for f in sdef.fields if f.name not in provided]
                raise TypeCheckError(f"Missing fields in '{sdef.name}' literal: {missing}", expr.span)
            # Normalize field order to match struct definition
            expr.fields = [(f.name, provided[f.name]) for f in sdef.fields]
            expr.ty = StructType(sdef.name)
            return expr.ty

        if isinstance(expr, FieldAccess):
            obj_ty = self._check_expr(expr.obj)
            if not isinstance(obj_ty, StructType):
                raise TypeCheckError(f"Cannot access field '{expr.field_name}' on {obj_ty}", expr.span)
            sdef = self.structs[obj_ty.name]
            for f in sdef.fields:
                if f.name == expr.field_name:
                    expr.ty = f.ty
                    return f.ty
            raise TypeCheckError(f"Struct '{obj_ty.name}' has no field '{expr.field_name}'", expr.span)

        if isinstance(expr, IndexAccess):
            obj_ty = self._check_expr(expr.obj)
            if isinstance(obj_ty, ListType):
                idx_ty = self._check_expr(expr.index, expected=INT_TYPE)
                if idx_ty != INT_TYPE:
                    raise TypeCheckError(f"List index must be int, got {idx_ty}", expr.span)
                expr.ty = obj_ty.elem
                return obj_ty.elem
            if isinstance(obj_ty, MapType):
                key_ty = self._check_expr(expr.index, expected=obj_ty.key)
                if key_ty != obj_ty.key:
                    raise TypeCheckError(f"Map key must be {obj_ty.key}, got {key_ty}", expr.span)
                expr.ty = obj_ty.val
                return obj_ty.val
            raise TypeCheckError(f"Indexing not supported on {obj_ty}", expr.span)

        if isinstance(expr, UnaryOp):
            op_ty = self._check_expr(expr.operand)
            if expr.op == UnaryOpKind.NEG:
                if not op_ty.is_numeric():
                    raise TypeCheckError(f"Unary '-' requires numeric operand, got {op_ty}", expr.span)
                expr.ty = op_ty
                return op_ty
            if expr.op == UnaryOpKind.NOT:
                if op_ty != BOOL_TYPE:
                    raise TypeCheckError(f"Logical '!'/'not' requires bool, got {op_ty}", expr.span)
                expr.ty = BOOL_TYPE
                return BOOL_TYPE

        if isinstance(expr, BinOp):
            lty = self._check_expr(expr.left)
            rty = self._check_expr(expr.right)
            if expr.op in (BinOpKind.AND, BinOpKind.OR):
                if lty != BOOL_TYPE or rty != BOOL_TYPE:
                    raise TypeCheckError(f"Logical '{expr.op.value}' requires bool operands, got {lty} and {rty}", expr.span)
                expr.ty = BOOL_TYPE
                return BOOL_TYPE
            if expr.op in (BinOpKind.EQ, BinOpKind.NE):
                if lty != rty:
                    if lty.is_numeric() and rty.is_numeric():
                        expr.left = _promote_to_float(expr.left)
                        expr.right = _promote_to_float(expr.right)
                    else:
                        raise TypeCheckError(f"Cannot compare {lty} and {rty}", expr.span)
                expr.ty = BOOL_TYPE
                return BOOL_TYPE
            if expr.op in (BinOpKind.LT, BinOpKind.LE, BinOpKind.GT, BinOpKind.GE):
                if lty.is_numeric() and rty.is_numeric():
                    if lty != rty:
                        expr.left = _promote_to_float(expr.left)
                        expr.right = _promote_to_float(expr.right)
                elif lty == STR_TYPE and rty == STR_TYPE:
                    pass
                else:
                    raise TypeCheckError(f"Cannot order-compare {lty} and {rty}", expr.span)
                expr.ty = BOOL_TYPE
                return BOOL_TYPE
            if expr.op == BinOpKind.ADD and lty == STR_TYPE and rty == STR_TYPE:
                expr.ty = STR_TYPE
                return STR_TYPE
            if expr.op in (BinOpKind.IDIV, BinOpKind.FLOOR_DIV, BinOpKind.MOD):
                if lty != INT_TYPE or rty != INT_TYPE:
                    raise TypeCheckError(
                        f"Integer operator '{expr.op.value}' requires int operands, got {lty} and {rty}",
                        expr.span,
                    )
                expr.ty = INT_TYPE
                return INT_TYPE
            if expr.op == BinOpKind.FDIV:
                if not lty.is_numeric() or not rty.is_numeric():
                    raise TypeCheckError(f"Division requires numeric operands, got {lty} and {rty}", expr.span)
                expr.left = _promote_to_float(expr.left)
                expr.right = _promote_to_float(expr.right)
                expr.ty = FLOAT_TYPE
                return FLOAT_TYPE
            if expr.op in (BinOpKind.ADD, BinOpKind.SUB, BinOpKind.MUL):
                if not lty.is_numeric() or not rty.is_numeric():
                    raise TypeCheckError(
                        f"Arithmetic operator '{expr.op.value}' invalid for {lty} and {rty}", expr.span
                    )
                if lty == FLOAT_TYPE or rty == FLOAT_TYPE:
                    expr.left = _promote_to_float(expr.left)
                    expr.right = _promote_to_float(expr.right)
                    expr.ty = FLOAT_TYPE
                    return FLOAT_TYPE
                expr.ty = INT_TYPE
                return INT_TYPE

        if isinstance(expr, CallExpr):
            if expr.func not in self.funcs:
                raise TypeCheckError(f"Undefined function '{expr.func}'", expr.span)
            callee = self.funcs[expr.func]
            if len(expr.args) != len(callee.params):
                raise TypeCheckError(
                    f"Function '{expr.func}' expects {len(callee.params)} args, got {len(expr.args)}",
                    expr.span,
                )
            for idx, (param, arg) in enumerate(zip(callee.params, expr.args)):
                if param.mode == ParamMode.INOUT:
                    if not isinstance(arg, VarExpr):
                        raise TypeCheckError(
                            f"Argument {idx + 1} to inout parameter '{param.name}' of '{expr.func}' must be a variable",
                            arg.span or expr.span,
                        )
                    _, mut = self._lookup(arg.name, arg.span or expr.span)
                    if not mut:
                        raise TypeCheckError(
                            f"Cannot pass read-only parameter '{arg.name}' to inout parameter '{param.name}'",
                            arg.span or expr.span,
                        )
                    if arg.name in self.active_iterables:
                        raise TypeCheckError(
                            f"Cannot pass actively iterated '{arg.name}' to inout parameter",
                            arg.span or expr.span,
                        )
                aty = self._check_expr(arg, expected=param.ty)
                if aty != param.ty:
                    if param.ty == FLOAT_TYPE and aty == INT_TYPE and param.mode == ParamMode.IN:
                        expr.args[idx] = _promote_to_float(arg)
                    else:
                        raise TypeCheckError(
                            f"Argument {idx + 1} ('{param.name}') of '{expr.func}' expects {param.ty}, got {aty}",
                            arg.span or expr.span,
                        )
            expr.ty = callee.return_type
            return callee.return_type

        if isinstance(expr, BuiltinExpr):
            return self._check_builtin(expr)

        raise TypeCheckError(f"Unhandled expression node: {type(expr).__name__}", expr.span)

    def _check_mut_var_arg(self, arg: Expr, op_name: str, span) -> IRType:
        if not isinstance(arg, VarExpr):
            raise TypeCheckError(f"'{op_name}' target must be a variable", span)
        ty, mut = self._lookup(arg.name, arg.span or span)
        if not mut:
            raise TypeCheckError(f"Cannot mutate read-only '{arg.name}' in '{op_name}'", span)
        if arg.name in self.active_iterables:
            raise TypeCheckError(f"Cannot mutate '{arg.name}' while iterating over it", span)
        arg.ty = ty
        return ty

    def _check_builtin(self, expr: BuiltinExpr) -> IRType:
        op = expr.op
        args = expr.args

        def expect_argc(n: int) -> None:
            if len(args) != n:
                raise TypeCheckError(f"Builtin '{op.value}' expects {n} args, got {len(args)}", expr.span)

        if op == BuiltinKind.LIST_PUSH:
            expect_argc(2)
            lty = self._check_mut_var_arg(args[0], op.value, expr.span)
            if not isinstance(lty, ListType):
                raise TypeCheckError(f"'push' requires a list, got {lty}", expr.span)
            vty = self._check_expr(args[1], expected=lty.elem)
            if vty != lty.elem:
                if lty.elem == FLOAT_TYPE and vty == INT_TYPE:
                    args[1] = _promote_to_float(args[1])
                else:
                    raise TypeCheckError(f"'push' expected {lty.elem}, got {vty}", expr.span)
            expr.ty = VOID_TYPE
            return VOID_TYPE

        if op == BuiltinKind.LIST_POP:
            expect_argc(1)
            lty = self._check_mut_var_arg(args[0], op.value, expr.span)
            if not isinstance(lty, ListType):
                raise TypeCheckError(f"'pop' requires a list, got {lty}", expr.span)
            expr.ty = lty.elem
            return lty.elem

        if op == BuiltinKind.LIST_LEN:
            expect_argc(1)
            lty = self._check_expr(args[0])
            if not isinstance(lty, ListType):
                raise TypeCheckError(f"'list_len' requires a list, got {lty}", expr.span)
            expr.ty = INT_TYPE
            return INT_TYPE

        if op == BuiltinKind.LIST_CONTAINS:
            expect_argc(2)
            lty = self._check_expr(args[0])
            if not isinstance(lty, ListType):
                raise TypeCheckError(f"'list_contains' requires a list, got {lty}", expr.span)
            vty = self._check_expr(args[1], expected=lty.elem)
            if vty != lty.elem:
                raise TypeCheckError(f"'list_contains' expected {lty.elem}, got {vty}", expr.span)
            expr.ty = BOOL_TYPE
            return BOOL_TYPE

        if op == BuiltinKind.LIST_SLICE:
            expect_argc(3)
            lty = self._check_expr(args[0])
            if not isinstance(lty, ListType):
                raise TypeCheckError(f"'list_slice' requires a list, got {lty}", expr.span)
            if self._check_expr(args[1], INT_TYPE) != INT_TYPE or self._check_expr(args[2], INT_TYPE) != INT_TYPE:
                raise TypeCheckError("'list_slice' start and end must be int", expr.span)
            expr.ty = lty
            return lty

        if op == BuiltinKind.MAP_HAS:
            expect_argc(2)
            mty = self._check_expr(args[0])
            if not isinstance(mty, MapType):
                raise TypeCheckError(f"'map_has' requires a map, got {mty}", expr.span)
            kty = self._check_expr(args[1], expected=mty.key)
            if kty != mty.key:
                raise TypeCheckError(f"'map_has' key expected {mty.key}, got {kty}", expr.span)
            expr.ty = BOOL_TYPE
            return BOOL_TYPE

        if op == BuiltinKind.MAP_REMOVE:
            expect_argc(2)
            mty = self._check_mut_var_arg(args[0], op.value, expr.span)
            if not isinstance(mty, MapType):
                raise TypeCheckError(f"'map_remove' requires a map, got {mty}", expr.span)
            kty = self._check_expr(args[1], expected=mty.key)
            if kty != mty.key:
                raise TypeCheckError(f"'map_remove' key expected {mty.key}, got {kty}", expr.span)
            expr.ty = VOID_TYPE
            return VOID_TYPE

        if op == BuiltinKind.MAP_LEN:
            expect_argc(1)
            mty = self._check_expr(args[0])
            if not isinstance(mty, MapType):
                raise TypeCheckError(f"'map_len' requires a map, got {mty}", expr.span)
            expr.ty = INT_TYPE
            return INT_TYPE

        if op == BuiltinKind.MAP_KEYS:
            expect_argc(1)
            mty = self._check_expr(args[0])
            if not isinstance(mty, MapType):
                raise TypeCheckError(f"'map_keys' requires a map, got {mty}", expr.span)
            expr.ty = ListType(mty.key)
            return expr.ty

        if op == BuiltinKind.MAP_GET_OR:
            expect_argc(3)
            mty = self._check_expr(args[0])
            if not isinstance(mty, MapType):
                raise TypeCheckError(f"'map_get_or' requires a map, got {mty}", expr.span)
            kty = self._check_expr(args[1], expected=mty.key)
            dty = self._check_expr(args[2], expected=mty.val)
            if kty != mty.key:
                raise TypeCheckError(f"'map_get_or' key expected {mty.key}, got {kty}", expr.span)
            if dty != mty.val:
                raise TypeCheckError(f"'map_get_or' default expected {mty.val}, got {dty}", expr.span)
            expr.ty = mty.val
            return mty.val

        if op == BuiltinKind.STR_LEN:
            expect_argc(1)
            if self._check_expr(args[0], STR_TYPE) != STR_TYPE:
                raise TypeCheckError("'str_len' requires str", expr.span)
            expr.ty = INT_TYPE
            return INT_TYPE

        if op == BuiltinKind.STR_SUBSTR:
            expect_argc(3)
            if self._check_expr(args[0], STR_TYPE) != STR_TYPE:
                raise TypeCheckError("'str_substr' requires str", expr.span)
            if self._check_expr(args[1], INT_TYPE) != INT_TYPE or self._check_expr(args[2], INT_TYPE) != INT_TYPE:
                raise TypeCheckError("'str_substr' indices must be int", expr.span)
            expr.ty = STR_TYPE
            return STR_TYPE

        if op in (BuiltinKind.STR_CONTAINS,):
            expect_argc(2)
            if self._check_expr(args[0], STR_TYPE) != STR_TYPE or self._check_expr(args[1], STR_TYPE) != STR_TYPE:
                raise TypeCheckError("'str_contains' requires str arguments", expr.span)
            expr.ty = BOOL_TYPE
            return BOOL_TYPE

        if op in (BuiltinKind.STR_UPPER, BuiltinKind.STR_LOWER, BuiltinKind.STR_TRIM):
            expect_argc(1)
            if self._check_expr(args[0], STR_TYPE) != STR_TYPE:
                raise TypeCheckError(f"'{op.value}' requires str", expr.span)
            expr.ty = STR_TYPE
            return STR_TYPE

        if op == BuiltinKind.STR_SPLIT:
            expect_argc(2)
            if self._check_expr(args[0], STR_TYPE) != STR_TYPE or self._check_expr(args[1], STR_TYPE) != STR_TYPE:
                raise TypeCheckError("'str_split' requires str arguments", expr.span)
            expr.ty = ListType(STR_TYPE)
            return expr.ty

        if op == BuiltinKind.STR_JOIN:
            expect_argc(2)
            lty = self._check_expr(args[0], ListType(STR_TYPE))
            sty = self._check_expr(args[1], STR_TYPE)
            if lty != ListType(STR_TYPE) or sty != STR_TYPE:
                raise TypeCheckError("'str_join' requires (list[str], str)", expr.span)
            expr.ty = STR_TYPE
            return STR_TYPE

        if op == BuiltinKind.STR_REPLACE:
            expect_argc(3)
            for a in args:
                if self._check_expr(a, STR_TYPE) != STR_TYPE:
                    raise TypeCheckError("'str_replace' requires 3 str arguments", expr.span)
            expr.ty = STR_TYPE
            return STR_TYPE

        if op == BuiltinKind.STR_CHAR_AT:
            expect_argc(2)
            if self._check_expr(args[0], STR_TYPE) != STR_TYPE or self._check_expr(args[1], INT_TYPE) != INT_TYPE:
                raise TypeCheckError("'str_char_at' requires (str, int)", expr.span)
            expr.ty = STR_TYPE
            return STR_TYPE

        if op == BuiltinKind.ABS:
            expect_argc(1)
            ty = self._check_expr(args[0])
            if not ty.is_numeric():
                raise TypeCheckError(f"'abs' requires int or float, got {ty}", expr.span)
            expr.ty = ty
            return ty

        if op in (BuiltinKind.MIN, BuiltinKind.MAX):
            expect_argc(2)
            t0 = self._check_expr(args[0])
            t1 = self._check_expr(args[1])
            if not t0.is_numeric() or not t1.is_numeric():
                raise TypeCheckError(f"'{op.value}' requires numeric operands", expr.span)
            if t0 != t1:
                args[0] = _promote_to_float(args[0])
                args[1] = _promote_to_float(args[1])
                expr.ty = FLOAT_TYPE
                return FLOAT_TYPE
            expr.ty = t0
            return t0

        if op == BuiltinKind.SQRT:
            expect_argc(1)
            t0 = self._check_expr(args[0])
            if not t0.is_numeric():
                raise TypeCheckError(f"'sqrt' requires numeric operand, got {t0}", expr.span)
            args[0] = _promote_to_float(args[0])
            expr.ty = FLOAT_TYPE
            return FLOAT_TYPE

        if op in (BuiltinKind.FLOOR, BuiltinKind.CEIL):
            expect_argc(1)
            t0 = self._check_expr(args[0])
            if not t0.is_numeric():
                raise TypeCheckError(f"'{op.value}' requires numeric operand, got {t0}", expr.span)
            args[0] = _promote_to_float(args[0])
            expr.ty = INT_TYPE
            return INT_TYPE

        if op == BuiltinKind.TO_INT:
            expect_argc(1)
            t0 = self._check_expr(args[0])
            if t0 not in (INT_TYPE, FLOAT_TYPE, BOOL_TYPE, STR_TYPE):
                raise TypeCheckError(f"'to_int' unsupported for {t0}", expr.span)
            expr.ty = INT_TYPE
            return INT_TYPE

        if op == BuiltinKind.TO_FLOAT:
            expect_argc(1)
            t0 = self._check_expr(args[0])
            if t0 not in (INT_TYPE, FLOAT_TYPE, STR_TYPE):
                raise TypeCheckError(f"'to_float' unsupported for {t0}", expr.span)
            expr.ty = FLOAT_TYPE
            return FLOAT_TYPE

        if op == BuiltinKind.TO_STR:
            expect_argc(1)
            t0 = self._check_expr(args[0])
            if t0 == VOID_TYPE:
                raise TypeCheckError("'to_str' cannot convert void", expr.span)
            expr.ty = STR_TYPE
            return STR_TYPE

        raise TypeCheckError(f"Unhandled builtin '{op}'", expr.span)


def typecheck(program: Program, infer_inout: bool = True) -> Program:
    """Validate and annotate a Program in-place and return it."""
    return TypeChecker(program, infer_inout=infer_inout).check()
