"""Python 3 AST frontend -> Universal Typed IR."""

from __future__ import annotations

import ast

from frontends.poly import PendingContains, PendingLen, PendingSlice, resolve_poly_builtins
from ir.errors import ParseError, SourceSpan, UnsupportedFeatureError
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
    PrimKind,
    PrimType,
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
)


_KNOWN_RUNTIME_HELPERS = {"_pg_idiv", "_pg_mod", "_pg_to_int", "_pg_fmt"}
_ALLOWED_IMPORTS = {"__future__", "copy", "math", "dataclasses", "typing"}


class PythonFrontend:
    """Parses Python 3 source into Polyglot-IR using Python's ast module."""

    def __init__(self, source: str, filename: str = "<python>") -> None:
        self.source = source
        self.filename = filename
        self.struct_names: set[str] = set()
        self.struct_fields: dict[str, list[str]] = {}
        self.scopes: list[set[str]] = []

    def _span(self, node: ast.AST) -> SourceSpan:
        return SourceSpan(
            line=getattr(node, "lineno", 1),
            col=getattr(node, "col_offset", 0) + 1,
            source=self.filename,
        )

    def parse(self) -> Program:
        try:
            tree = ast.parse(self.source, filename=self.filename)
        except SyntaxError as exc:
            raise ParseError(exc.msg, SourceSpan(exc.lineno or 1, exc.offset or 1, self.filename)) from exc

        structs: list[StructDef] = []
        functions: list[FuncDef] = []
        top_stmts: list[ast.stmt] = []

        # Pre-register struct names so annotations in any order resolve
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                self.struct_names.add(stmt.name)

        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name not in _ALLOWED_IMPORTS:
                        raise UnsupportedFeatureError(
                            f"Unsupported import '{alias.name}'", self._span(stmt)
                        )
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.module not in _ALLOWED_IMPORTS:
                    raise UnsupportedFeatureError(
                        f"Unsupported import from '{stmt.module}'", self._span(stmt)
                    )
            elif isinstance(stmt, ast.ClassDef):
                sdef = self._parse_class(stmt)
                self.struct_fields[sdef.name] = [f.name for f in sdef.fields]
                structs.append(sdef)
            elif isinstance(stmt, ast.FunctionDef):
                if stmt.name in _KNOWN_RUNTIME_HELPERS:
                    continue
                functions.append(self._parse_func(stmt))
            elif isinstance(stmt, ast.If) and self._is_main_guard(stmt):
                # Allow `if __name__ == "__main__": main()`
                if len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Expr) and isinstance(stmt.body[0].value, ast.Call):
                    c = stmt.body[0].value
                    if isinstance(c.func, ast.Name) and c.func.id == "main" and not c.args:
                        continue
                top_stmts.extend(stmt.body)
            elif isinstance(stmt, (ast.AsyncFunctionDef, ast.Try, ast.With, ast.Global, ast.Nonlocal)):
                raise UnsupportedFeatureError(
                    f"Unsupported Python top-level construct '{type(stmt).__name__}'", self._span(stmt)
                )
            else:
                top_stmts.append(stmt)

        if top_stmts:
            if any(f.name == "main" for f in functions):
                raise ParseError("Cannot have both top-level statements and def main()")
            self.scopes = [set()]
            body = self._parse_block(top_stmts)
            functions.append(FuncDef("main", [], VOID_TYPE, body))

        return Program(structs=structs, functions=functions)

    def _is_main_guard(self, stmt: ast.If) -> bool:
        t = stmt.test
        return (
            isinstance(t, ast.Compare)
            and isinstance(t.left, ast.Name)
            and t.left.id == "__name__"
            and len(t.ops) == 1
            and isinstance(t.ops[0], ast.Eq)
            and len(t.comparators) == 1
            and isinstance(t.comparators[0], ast.Constant)
            and t.comparators[0].value == "__main__"
        )

    def _parse_type(self, node: ast.expr | None) -> IRType:
        if node is None:
            return VOID_TYPE
        if isinstance(node, ast.Constant) and node.value is None:
            return VOID_TYPE
        if isinstance(node, ast.Name):
            mapping = {
                "int": INT_TYPE,
                "float": FLOAT_TYPE,
                "bool": BOOL_TYPE,
                "str": STR_TYPE,
                "None": VOID_TYPE,
            }
            if node.id in mapping:
                return mapping[node.id]
            if node.id in self.struct_names:
                return StructType(node.id)
            raise UnsupportedFeatureError(f"Unsupported type annotation '{node.id}'", self._span(node))
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base in ("list", "List"):
                return ListType(self._parse_type(node.slice))
            if base in ("dict", "Dict"):
                if not isinstance(node.slice, ast.Tuple) or len(node.slice.elts) != 2:
                    raise ParseError("dict type must have 2 type arguments: dict[K, V]", self._span(node))
                return MapType(self._parse_type(node.slice.elts[0]), self._parse_type(node.slice.elts[1]))
        raise UnsupportedFeatureError(f"Unsupported type expression '{ast.dump(node)}'", self._span(node))

    def _parse_class(self, cls: ast.ClassDef) -> StructDef:
        if cls.bases:
            raise UnsupportedFeatureError("Class inheritance is not supported", self._span(cls))
        fields: list[Param] = []
        for stmt in cls.body:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                fields.append(Param(stmt.target.id, self._parse_type(stmt.annotation), span=self._span(stmt)))
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue  # docstring
            else:
                raise UnsupportedFeatureError(
                    f"Only typed fields are supported in struct/dataclass '{cls.name}'", self._span(stmt)
                )
        return StructDef(cls.name, fields, span=self._span(cls))

    def _parse_func(self, fn: ast.FunctionDef) -> FuncDef:
        if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.posonlyargs:
            raise UnsupportedFeatureError(f"Variadic/kwonly args unsupported in '{fn.name}'", self._span(fn))
        if fn.decorator_list:
            raise UnsupportedFeatureError(f"Decorators unsupported on function '{fn.name}'", self._span(fn))

        params: list[Param] = []
        self.scopes = [set()]
        for arg in fn.args.args:
            if arg.annotation is None:
                raise ParseError(f"Parameter '{arg.arg}' in '{fn.name}' requires a type annotation", self._span(arg))
            ty = self._parse_type(arg.annotation)
            params.append(Param(arg.arg, ty, ParamMode.IN, span=self._span(arg)))
            self.scopes[0].add(arg.arg)

        ret_ty = self._parse_type(fn.returns) if fn.returns is not None else VOID_TYPE
        body = self._parse_block(fn.body)
        return FuncDef(fn.name, params, ret_ty, body, span=self._span(fn))

    def _is_declared(self, name: str) -> bool:
        return any(name in s for s in self.scopes)

    def _parse_block(self, stmts: list[ast.stmt]) -> list[Stmt]:
        out: list[Stmt] = []
        i = 0
        while i < len(stmts):
            st = stmts[i]
            # Pattern generated by PythonBackend for map (k, v) iteration:
            # for k in sorted(m.keys()):
            #     v = m[k]
            if isinstance(st, ast.Pass):
                i += 1
                continue
            out.append(self._parse_stmt(st))
            i += 1
        return out

    def _parse_stmt(self, st: ast.stmt) -> Stmt:
        sp = self._span(st)
        if isinstance(st, ast.AnnAssign):
            if not isinstance(st.target, ast.Name) or st.value is None:
                raise UnsupportedFeatureError("Annotated assignment requires simple variable and value", sp)
            ty = self._parse_type(st.annotation)
            val = self._parse_expr(st.value)
            name = st.target.id
            if self._is_declared(name):
                return AssignStmt(VarLValue(name, span=sp), val, span=sp)
            self.scopes[-1].add(name)
            return VarDecl(name, ty, val, span=sp)

        if isinstance(st, ast.Assign):
            if len(st.targets) != 1:
                raise UnsupportedFeatureError("Chained assignment is not supported", sp)
            tgt = st.targets[0]
            val = self._parse_expr(st.value)
            if isinstance(tgt, ast.Name) and not self._is_declared(tgt.id):
                self.scopes[-1].add(tgt.id)
                return VarDecl(tgt.id, None, val, span=sp)
            return AssignStmt(self._parse_lvalue(tgt), val, span=sp)

        if isinstance(st, ast.AugAssign):
            op = self._map_binop(st.op, sp, is_aug=True)
            return AugAssignStmt(self._parse_lvalue(st.target), op, self._parse_expr(st.value), span=sp)

        if isinstance(st, ast.If):
            cond = self._parse_expr(st.test)
            self.scopes.append(set())
            then_b = self._parse_block(st.body)
            self.scopes.pop()
            self.scopes.append(set())
            else_b = self._parse_block(st.orelse) if st.orelse else []
            self.scopes.pop()
            return IfStmt(cond, then_b, else_b, span=sp)

        if isinstance(st, ast.While):
            if st.orelse:
                raise UnsupportedFeatureError("while...else is not supported", sp)
            cond = self._parse_expr(st.test)
            self.scopes.append(set())
            body = self._parse_block(st.body)
            self.scopes.pop()
            return WhileStmt(cond, body, span=sp)

        if isinstance(st, ast.For):
            if st.orelse:
                raise UnsupportedFeatureError("for...else is not supported", sp)
            # Check range(...)
            if (
                isinstance(st.target, ast.Name)
                and isinstance(st.iter, ast.Call)
                and isinstance(st.iter.func, ast.Name)
                and st.iter.func.id == "range"
            ):
                rargs = st.iter.args
                if len(rargs) == 1:
                    start, end, step = IntLit(0, span=sp), self._parse_expr(rargs[0]), None
                elif len(rargs) == 2:
                    start, end, step = self._parse_expr(rargs[0]), self._parse_expr(rargs[1]), None
                elif len(rargs) == 3:
                    start, end, step = self._parse_expr(rargs[0]), self._parse_expr(rargs[1]), self._parse_expr(rargs[2])
                else:
                    raise ParseError("Invalid range() call", sp)
                self.scopes.append({st.target.id})
                body = self._parse_block(st.body)
                self.scopes.pop()
                return ForRangeStmt(st.target.id, start, end, inclusive=False, step=step, body=body, span=sp)

            # Check `for k in sorted(m.keys()):` generated by PythonBackend
            iter_node = st.iter
            if (
                isinstance(iter_node, ast.Call)
                and isinstance(iter_node.func, ast.Name)
                and iter_node.func.id == "sorted"
                and len(iter_node.args) == 1
                and isinstance(iter_node.args[0], ast.Call)
                and isinstance(iter_node.args[0].func, ast.Attribute)
                and iter_node.args[0].func.attr == "keys"
            ):
                map_expr = self._parse_expr(iter_node.args[0].func.value)
                if isinstance(st.target, ast.Name):
                    # Check if first stmt is `v = m[k]` (PythonBackend map key-val pattern)
                    if (
                        st.body
                        and isinstance(st.body[0], ast.Assign)
                        and len(st.body[0].targets) == 1
                        and isinstance(st.body[0].targets[0], ast.Name)
                        and isinstance(st.body[0].value, ast.Subscript)
                        and isinstance(st.body[0].value.slice, ast.Name)
                        and st.body[0].value.slice.id == st.target.id
                        and ast.dump(st.body[0].value.value) == ast.dump(iter_node.args[0].func.value)
                    ):
                        val_name = st.body[0].targets[0].id
                        self.scopes.append({st.target.id, val_name})
                        body = self._parse_block(st.body[1:])
                        self.scopes.pop()
                        return ForEachStmt(val_name, st.target.id, map_expr, body, span=sp)
                    self.scopes.append({st.target.id})
                    body = self._parse_block(st.body)
                    self.scopes.pop()
                    return ForEachStmt(st.target.id, None, map_expr, body, span=sp)

            # Check `for k, v in m.items():`
            if (
                isinstance(st.target, ast.Tuple)
                and len(st.target.elts) == 2
                and all(isinstance(e, ast.Name) for e in st.target.elts)
                and isinstance(st.iter, ast.Call)
                and isinstance(st.iter.func, ast.Attribute)
                and st.iter.func.attr == "items"
                and not st.iter.args
            ):
                k_name = st.target.elts[0].id  # type: ignore[attr-defined]
                v_name = st.target.elts[1].id  # type: ignore[attr-defined]
                map_expr = self._parse_expr(st.iter.func.value)
                self.scopes.append({k_name, v_name})
                body = self._parse_block(st.body)
                self.scopes.pop()
                return ForEachStmt(v_name, k_name, map_expr, body, span=sp)

            if not isinstance(st.target, ast.Name):
                raise UnsupportedFeatureError("Tuple unpacking only supported for dict.items()", sp)
            iterable = self._parse_expr(st.iter)
            self.scopes.append({st.target.id})
            body = self._parse_block(st.body)
            self.scopes.pop()
            return ForEachStmt(st.target.id, None, iterable, body, span=sp)

        if isinstance(st, ast.Break):
            return BreakStmt(span=sp)
        if isinstance(st, ast.Continue):
            return ContinueStmt(span=sp)
        if isinstance(st, ast.Return):
            return ReturnStmt(self._parse_expr(st.value) if st.value is not None else None, span=sp)

        if isinstance(st, ast.Expr):
            if (
                isinstance(st.value, ast.Call)
                and isinstance(st.value.func, ast.Name)
                and st.value.func.id == "print"
            ):
                if st.value.keywords:
                    raise UnsupportedFeatureError("print() keyword arguments are not supported", sp)
                args = [self._unwrap_pg_fmt(a) for a in st.value.args]
                return PrintStmt(args, span=sp)
            return ExprStmt(self._parse_expr(st.value), span=sp)

        raise UnsupportedFeatureError(f"Unsupported Python statement '{type(st).__name__}'", sp)

    def _unwrap_pg_fmt(self, node: ast.expr) -> Expr:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_pg_fmt"
            and len(node.args) == 1
        ):
            return self._parse_expr(node.args[0])
        return self._parse_expr(node)

    def _parse_lvalue(self, node: ast.expr) -> LValue:
        sp = self._span(node)
        if isinstance(node, ast.Name):
            return VarLValue(node.id, span=sp)
        if isinstance(node, ast.Attribute):
            return FieldLValue(self._parse_lvalue(node.value), node.attr, span=sp)
        if isinstance(node, ast.Subscript):
            return IndexLValue(self._parse_lvalue(node.value), self._parse_expr(node.slice), span=sp)
        raise UnsupportedFeatureError(f"Unsupported assignment target '{ast.dump(node)}'", sp)

    def _map_binop(self, op: ast.operator, sp: SourceSpan, is_aug: bool = False) -> BinOpKind:
        if isinstance(op, ast.Add):
            return BinOpKind.ADD
        if isinstance(op, ast.Sub):
            return BinOpKind.SUB
        if isinstance(op, ast.Mult):
            return BinOpKind.MUL
        if isinstance(op, ast.Div):
            if is_aug:
                raise UnsupportedFeatureError("'/=' is ambiguous across int/float; use x = x / y or //=", sp)
            return BinOpKind.FDIV
        if isinstance(op, ast.FloorDiv):
            return BinOpKind.FLOOR_DIV
        if isinstance(op, ast.Mod):
            return BinOpKind.MOD
        raise UnsupportedFeatureError(f"Unsupported binary operator '{type(op).__name__}'", sp)

    def _parse_expr(self, node: ast.expr) -> Expr:
        sp = self._span(node)
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return BoolLit(v, span=sp)
            if isinstance(v, int):
                return IntLit(v, span=sp)
            if isinstance(v, float):
                return FloatLit(v, span=sp)
            if isinstance(v, str):
                return StrLit(v, span=sp)
            raise UnsupportedFeatureError(f"Unsupported literal {v!r}", sp)

        if isinstance(node, ast.Name):
            return VarExpr(node.id, span=sp)

        if isinstance(node, ast.List):
            return ListLit([self._parse_expr(e) for e in node.elts], span=sp)

        if isinstance(node, ast.Dict):
            entries: list[tuple[Expr, Expr]] = []
            for k, v in zip(node.keys, node.values):
                if k is None:
                    raise UnsupportedFeatureError("Dict unpacking (**d) is not supported", sp)
                entries.append((self._parse_expr(k), self._parse_expr(v)))
            return MapLit(entries, span=sp)

        if isinstance(node, ast.JoinedStr):
            # Lower f-string into STR_CAT + TO_STR
            parts: list[Expr] = []
            for v in node.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    if v.value:
                        parts.append(StrLit(v.value, span=sp))
                elif isinstance(v, ast.FormattedValue):
                    if v.format_spec is not None:
                        raise UnsupportedFeatureError("f-string format specs are not supported", sp)
                    parts.append(BuiltinExpr(BuiltinKind.TO_STR, [self._parse_expr(v.value)], span=sp))
            if not parts:
                return StrLit("", span=sp)
            acc = parts[0]
            for p in parts[1:]:
                acc = BinOp(BinOpKind.ADD, acc, p, span=sp)
            return acc

        if isinstance(node, ast.Attribute):
            return FieldAccess(self._parse_expr(node.value), node.attr, span=sp)

        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                if node.slice.step is not None:
                    raise UnsupportedFeatureError("Slice step is not supported", sp)
                obj = self._parse_expr(node.value)
                lo = self._parse_expr(node.slice.lower) if node.slice.lower else IntLit(0, span=sp)
                if node.slice.upper:
                    hi = self._parse_expr(node.slice.upper)
                else:
                    hi = PendingLen(obj, sp)
                return PendingSlice(obj, lo, hi, sp)
            return IndexAccess(self._parse_expr(node.value), self._parse_expr(node.slice), span=sp)

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool):
                    return IntLit(-node.operand.value, span=sp)
                return UnaryOp(UnaryOpKind.NEG, self._parse_expr(node.operand), span=sp)
            if isinstance(node.op, ast.UAdd):
                return self._parse_expr(node.operand)
            if isinstance(node.op, ast.Not):
                return UnaryOp(UnaryOpKind.NOT, self._parse_expr(node.operand), span=sp)
            raise UnsupportedFeatureError(f"Unsupported unary operator '{type(node.op).__name__}'", sp)

        if isinstance(node, ast.BinOp):
            return BinOp(self._map_binop(node.op, sp), self._parse_expr(node.left), self._parse_expr(node.right), span=sp)

        if isinstance(node, ast.BoolOp):
            op = BinOpKind.AND if isinstance(node.op, ast.And) else BinOpKind.OR
            acc = self._parse_expr(node.values[0])
            for v in node.values[1:]:
                acc = BinOp(op, acc, self._parse_expr(v), span=sp)
            return acc

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise UnsupportedFeatureError("Chained comparisons are not supported", sp)
            op = node.ops[0]
            l = self._parse_expr(node.left)
            r = self._parse_expr(node.comparators[0])
            if isinstance(op, ast.In):
                return PendingContains(r, l, sp)
            if isinstance(op, ast.NotIn):
                return UnaryOp(UnaryOpKind.NOT, PendingContains(r, l, sp), span=sp)
            cmap = {
                ast.Eq: BinOpKind.EQ,
                ast.NotEq: BinOpKind.NE,
                ast.Lt: BinOpKind.LT,
                ast.LtE: BinOpKind.LE,
                ast.Gt: BinOpKind.GT,
                ast.GtE: BinOpKind.GE,
            }
            if type(op) not in cmap:
                raise UnsupportedFeatureError(f"Unsupported comparison '{type(op).__name__}'", sp)
            return BinOp(cmap[type(op)], l, r, span=sp)

        if isinstance(node, ast.Call):
            return self._parse_call(node)

        raise UnsupportedFeatureError(f"Unsupported Python expression '{type(node).__name__}'", sp)

    def _parse_call(self, call: ast.Call) -> Expr:
        sp = self._span(call)
        # Attribute calls: obj.method(...)
        if isinstance(call.func, ast.Attribute):
            obj_node = call.func.value
            m = call.func.attr
            # copy.deepcopy(x) -> x
            if isinstance(obj_node, ast.Name) and obj_node.id == "copy" and m == "deepcopy" and len(call.args) == 1:
                return self._parse_expr(call.args[0])
            # math.*
            if isinstance(obj_node, ast.Name) and obj_node.id == "math":
                if m == "sqrt" and len(call.args) == 1:
                    return BuiltinExpr(BuiltinKind.SQRT, [self._parse_expr(call.args[0])], span=sp)
                if m == "floor" and len(call.args) == 1:
                    return BuiltinExpr(BuiltinKind.FLOOR, [self._parse_expr(call.args[0])], span=sp)
                if m == "ceil" and len(call.args) == 1:
                    return BuiltinExpr(BuiltinKind.CEIL, [self._parse_expr(call.args[0])], span=sp)
                raise UnsupportedFeatureError(f"Unsupported math.{m}()", sp)

            if call.keywords:
                raise UnsupportedFeatureError(f"Keyword args unsupported in method '.{m}'", sp)

            obj = self._parse_expr(obj_node)
            if m == "pop" and len(call.args) == 2:
                return BuiltinExpr(BuiltinKind.MAP_REMOVE, [obj, self._parse_expr(call.args[0])], span=sp)
            args = [self._parse_expr(a) for a in call.args]
            if m == "append" and len(args) == 1:
                return BuiltinExpr(BuiltinKind.LIST_PUSH, [obj, args[0]], span=sp)
            if m == "pop" and len(args) == 0:
                return BuiltinExpr(BuiltinKind.LIST_POP, [obj], span=sp)
            if m == "get" and len(args) == 2:
                return BuiltinExpr(BuiltinKind.MAP_GET_OR, [obj, args[0], args[1]], span=sp)
            if m == "upper" and len(args) == 0:
                return BuiltinExpr(BuiltinKind.STR_UPPER, [obj], span=sp)
            if m == "lower" and len(args) == 0:
                return BuiltinExpr(BuiltinKind.STR_LOWER, [obj], span=sp)
            if m == "strip" and len(args) == 0:
                return BuiltinExpr(BuiltinKind.STR_TRIM, [obj], span=sp)
            if m == "split" and len(args) == 1:
                return BuiltinExpr(BuiltinKind.STR_SPLIT, [obj, args[0]], span=sp)
            if m == "join" and len(args) == 1:
                return BuiltinExpr(BuiltinKind.STR_JOIN, [args[0], obj], span=sp)
            if m == "replace" and len(args) == 2:
                return BuiltinExpr(BuiltinKind.STR_REPLACE, [obj, args[0], args[1]], span=sp)
            raise UnsupportedFeatureError(f"Unsupported method '.{m}()'", sp)

        if isinstance(call.func, ast.Name):
            fname = call.func.id
            if fname in ("eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals"):
                raise UnsupportedFeatureError(f"Dynamic Python builtin '{fname}()' is not supported", sp)
            # Struct construction (positional or keyword)
            if fname in self.struct_names:
                if call.keywords:
                    fields = [(kw.arg or "", self._parse_expr(kw.value)) for kw in call.keywords]
                    return StructLit(fname, fields, span=sp)
                fnames = self.struct_fields.get(fname, [])
                if len(call.args) != len(fnames):
                    raise ParseError(f"Struct '{fname}' expects {len(fnames)} args, got {len(call.args)}", sp)
                fields = [(fn, self._parse_expr(a)) for fn, a in zip(fnames, call.args)]
                return StructLit(fname, fields, span=sp)

            if call.keywords:
                raise UnsupportedFeatureError(f"Keyword arguments unsupported in '{fname}()'", sp)

            if fname == "sorted" and len(call.args) == 1:
                # Handle sorted(list(m.keys())) emitted by PythonBackend
                arg0 = call.args[0]
                if (
                    isinstance(arg0, ast.Call)
                    and isinstance(arg0.func, ast.Name)
                    and arg0.func.id == "list"
                    and len(arg0.args) == 1
                    and isinstance(arg0.args[0], ast.Call)
                    and isinstance(arg0.args[0].func, ast.Attribute)
                    and arg0.args[0].func.attr == "keys"
                ):
                    return BuiltinExpr(BuiltinKind.MAP_KEYS, [self._parse_expr(arg0.args[0].func.value)], span=sp)
                raise UnsupportedFeatureError("sorted() only supported on dict.keys()", sp)

            args = [self._parse_expr(a) for a in call.args]
            if fname == "_pg_idiv" and len(args) == 2:
                return BinOp(BinOpKind.IDIV, args[0], args[1], span=sp)
            if fname == "_pg_mod" and len(args) == 2:
                return BinOp(BinOpKind.MOD, args[0], args[1], span=sp)
            if fname == "_pg_to_int" and len(args) == 1:
                return BuiltinExpr(BuiltinKind.TO_INT, [args[0]], span=sp)
            if fname == "_pg_fmt" and len(args) == 1:
                return BuiltinExpr(BuiltinKind.TO_STR, [args[0]], span=sp)
            if fname == "len" and len(args) == 1:
                return PendingLen(args[0], sp)
            if fname == "abs" and len(args) == 1:
                return BuiltinExpr(BuiltinKind.ABS, [args[0]], span=sp)
            if fname == "min" and len(args) == 2:
                return BuiltinExpr(BuiltinKind.MIN, args, span=sp)
            if fname == "max" and len(args) == 2:
                return BuiltinExpr(BuiltinKind.MAX, args, span=sp)
            if fname == "int" and len(args) == 1:
                return BuiltinExpr(BuiltinKind.TO_INT, args, span=sp)
            if fname == "float" and len(args) == 1:
                return BuiltinExpr(BuiltinKind.TO_FLOAT, args, span=sp)
            if fname == "str" and len(args) == 1:
                return BuiltinExpr(BuiltinKind.TO_STR, args, span=sp)

            return CallExpr(fname, args, span=sp)

        raise UnsupportedFeatureError("Indirect/dynamic calls are not supported", sp)


def parse_python(source: str, filename: str = "<python>") -> Program:
    prog = PythonFrontend(source, filename).parse()
    return resolve_poly_builtins(prog)
