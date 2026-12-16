"""Shared polymorphic builtin resolution pass for all frontends."""

from __future__ import annotations

from ir.errors import SourceSpan
from ir.nodes import (
    BOOL_TYPE,
    FLOAT_TYPE,
    INT_TYPE,
    STR_TYPE,
    AssignStmt,
    AugAssignStmt,
    BinOp,
    BinOpKind,
    BoolLit,
    BuiltinExpr,
    BuiltinKind,
    CallExpr,
    Expr,
    ExprStmt,
    FieldAccess,
    FieldLValue,
    FloatLit,
    ForEachStmt,
    ForRangeStmt,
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
    PrintStmt,
    Program,
    ReturnStmt,
    Stmt,
    StrLit,
    StructLit,
    StructType,
    UnaryOp,
    VarDecl,
    VarExpr,
    WhileStmt,
)


class PendingLen(BuiltinExpr):
    def __init__(self, obj: Expr, span: SourceSpan | None = None) -> None:
        super().__init__(BuiltinKind.LIST_LEN, [obj], span=span)


class PendingContains(BuiltinExpr):
    def __init__(self, container: Expr, item: Expr, span: SourceSpan | None = None) -> None:
        super().__init__(BuiltinKind.LIST_CONTAINS, [container, item], span=span)


class PendingSlice(BuiltinExpr):
    def __init__(self, obj: Expr, lo: Expr, hi: Expr, span: SourceSpan | None = None) -> None:
        super().__init__(BuiltinKind.LIST_SLICE, [obj, lo, hi], span=span)


class PendingDiv(BinOp):
    """Language '/' operator resolved to IDIV (int/int) or FDIV (float)."""

    def __init__(self, left: Expr, right: Expr, span: SourceSpan | None = None) -> None:
        super().__init__(BinOpKind.IDIV, left, right, span=span)


class PendingEq(BinOp):
    """Equality node resolved before typecheck."""


def resolve_poly_builtins(prog: Program) -> Program:
    """Resolve polymorphic len/contains/slice/indexing nodes using shallow type inference."""
    struct_fields = {s.name: {f.name: f.ty for f in s.fields} for s in prog.structs}
    func_rets = {f.name: f.return_type for f in prog.functions}

    def infer(e: Expr, env: dict[str, IRType]) -> IRType | None:
        if isinstance(e, IntLit):
            return INT_TYPE
        if isinstance(e, FloatLit):
            return FLOAT_TYPE
        if isinstance(e, BoolLit):
            return BOOL_TYPE
        if isinstance(e, StrLit):
            return STR_TYPE
        if isinstance(e, VarExpr):
            return env.get(e.name)
        if isinstance(e, StructLit):
            return StructType(e.struct_name)
        if isinstance(e, ListLit):
            if e.explicit_elem_type is not None:
                return ListType(e.explicit_elem_type)
            if e.elems:
                et = infer(e.elems[0], env)
                return ListType(et) if et else None
        if isinstance(e, MapLit):
            if e.explicit_key_type is not None and e.explicit_val_type is not None:
                return MapType(e.explicit_key_type, e.explicit_val_type)
            if e.entries:
                kt = infer(e.entries[0][0], env)
                vt = infer(e.entries[0][1], env)
                return MapType(kt, vt) if kt and vt else None
        if isinstance(e, FieldAccess):
            ot = infer(e.obj, env)
            if isinstance(ot, StructType):
                return struct_fields.get(ot.name, {}).get(e.field_name)
        if isinstance(e, IndexAccess):
            ot = infer(e.obj, env)
            if isinstance(ot, ListType):
                return ot.elem
            if isinstance(ot, MapType):
                return ot.val
        if isinstance(e, CallExpr):
            return func_rets.get(e.func)
        if isinstance(e, BinOp):
            lt = infer(e.left, env)
            rt = infer(e.right, env)
            if e.op == BinOpKind.ADD and (lt == STR_TYPE or rt == STR_TYPE):
                return STR_TYPE
            if e.op == BinOpKind.FDIV:
                return FLOAT_TYPE
            if isinstance(e, PendingDiv):
                return FLOAT_TYPE if (lt == FLOAT_TYPE or rt == FLOAT_TYPE) else INT_TYPE
            if e.op in (BinOpKind.EQ, BinOpKind.NE, BinOpKind.LT, BinOpKind.LE, BinOpKind.GT, BinOpKind.GE, BinOpKind.AND, BinOpKind.OR):
                return BOOL_TYPE
            return lt or rt
        if isinstance(e, BuiltinExpr):
            if e.op in (
                BuiltinKind.STR_UPPER, BuiltinKind.STR_LOWER, BuiltinKind.STR_TRIM,
                BuiltinKind.STR_JOIN, BuiltinKind.STR_REPLACE, BuiltinKind.STR_SUBSTR,
                BuiltinKind.STR_CHAR_AT, BuiltinKind.TO_STR,
            ):
                return STR_TYPE
            if e.op == BuiltinKind.STR_SPLIT:
                return ListType(STR_TYPE)
            if e.op in (BuiltinKind.LIST_LEN, BuiltinKind.MAP_LEN, BuiltinKind.STR_LEN, BuiltinKind.FLOOR, BuiltinKind.CEIL, BuiltinKind.TO_INT):
                return INT_TYPE
            if e.op in (BuiltinKind.SQRT, BuiltinKind.TO_FLOAT):
                return FLOAT_TYPE
            if e.op in (BuiltinKind.LIST_CONTAINS, BuiltinKind.STR_CONTAINS, BuiltinKind.MAP_HAS):
                return BOOL_TYPE
        return None

    def fix_expr(e: Expr, env: dict[str, IRType]) -> Expr:
        if isinstance(e, ListLit):
            e.elems = [fix_expr(x, env) for x in e.elems]
        elif isinstance(e, MapLit):
            e.entries = [(fix_expr(k, env), fix_expr(v, env)) for k, v in e.entries]
        elif isinstance(e, StructLit):
            e.fields = [(k, fix_expr(v, env)) for k, v in e.fields]
        elif isinstance(e, FieldAccess):
            e.obj = fix_expr(e.obj, env)
        elif isinstance(e, IndexAccess):
            e.obj = fix_expr(e.obj, env)
            e.index = fix_expr(e.index, env)
            if infer(e.obj, env) == STR_TYPE:
                return BuiltinExpr(BuiltinKind.STR_CHAR_AT, [e.obj, e.index], span=e.span)
        elif isinstance(e, UnaryOp):
            e.operand = fix_expr(e.operand, env)
        elif isinstance(e, PendingDiv):
            e.left = fix_expr(e.left, env)
            e.right = fix_expr(e.right, env)
            lt = infer(e.left, env)
            rt = infer(e.right, env)
            if lt == FLOAT_TYPE or rt == FLOAT_TYPE:
                return BinOp(BinOpKind.FDIV, e.left, e.right, span=e.span)
            return BinOp(BinOpKind.IDIV, e.left, e.right, span=e.span)
        elif isinstance(e, BinOp):
            e.left = fix_expr(e.left, env)
            e.right = fix_expr(e.right, env)
        elif isinstance(e, CallExpr):
            e.args = [fix_expr(a, env) for a in e.args]
        elif isinstance(e, BuiltinExpr):
            e.args = [fix_expr(a, env) for a in e.args]
            ty0 = infer(e.args[0], env)
            if isinstance(e, PendingLen):
                if ty0 == STR_TYPE:
                    return BuiltinExpr(BuiltinKind.STR_LEN, e.args, span=e.span)
                if isinstance(ty0, MapType):
                    return BuiltinExpr(BuiltinKind.MAP_LEN, e.args, span=e.span)
                return BuiltinExpr(BuiltinKind.LIST_LEN, e.args, span=e.span)
            if isinstance(e, PendingContains):
                if ty0 == STR_TYPE:
                    return BuiltinExpr(BuiltinKind.STR_CONTAINS, e.args, span=e.span)
                if isinstance(ty0, MapType):
                    return BuiltinExpr(BuiltinKind.MAP_HAS, e.args, span=e.span)
                return BuiltinExpr(BuiltinKind.LIST_CONTAINS, e.args, span=e.span)
            if isinstance(e, PendingSlice):
                if ty0 == STR_TYPE:
                    return BuiltinExpr(BuiltinKind.STR_SUBSTR, e.args, span=e.span)
                return BuiltinExpr(BuiltinKind.LIST_SLICE, e.args, span=e.span)
        return e

    def fix_lv(lv: LValue, env: dict[str, IRType]) -> None:
        if isinstance(lv, FieldLValue):
            fix_lv(lv.target, env)
        elif isinstance(lv, IndexLValue):
            fix_lv(lv.target, env)
            lv.index = fix_expr(lv.index, env)

    def fix_stmts(stmts: list[Stmt], env: dict[str, IRType]) -> None:
        for st in stmts:
            if isinstance(st, VarDecl):
                st.init = fix_expr(st.init, env)
                ty = st.ty or infer(st.init, env)
                if ty:
                    env[st.name] = ty
            elif isinstance(st, (AssignStmt, AugAssignStmt)):
                fix_lv(st.target, env)
                st.value = fix_expr(st.value, env)
            elif isinstance(st, IfStmt):
                st.cond = fix_expr(st.cond, env)
                fix_stmts(st.then_body, dict(env))
                fix_stmts(st.else_body, dict(env))
            elif isinstance(st, WhileStmt):
                st.cond = fix_expr(st.cond, env)
                fix_stmts(st.body, dict(env))
            elif isinstance(st, ForRangeStmt):
                st.start = fix_expr(st.start, env)
                st.end = fix_expr(st.end, env)
                if st.step:
                    st.step = fix_expr(st.step, env)
                sub = dict(env)
                sub[st.var] = INT_TYPE
                fix_stmts(st.body, sub)
            elif isinstance(st, ForEachStmt):
                st.iterable = fix_expr(st.iterable, env)
                ity = infer(st.iterable, env)
                sub = dict(env)
                if isinstance(ity, ListType):
                    sub[st.var] = ity.elem
                elif isinstance(ity, MapType):
                    if st.key_var:
                        sub[st.key_var] = ity.key
                        sub[st.var] = ity.val
                    else:
                        sub[st.var] = ity.key
                fix_stmts(st.body, sub)
            elif isinstance(st, ReturnStmt) and st.value:
                st.value = fix_expr(st.value, env)
            elif isinstance(st, ExprStmt):
                st.expr = fix_expr(st.expr, env)
            elif isinstance(st, PrintStmt):
                st.args = [fix_expr(a, env) for a in st.args]

    for fn in prog.functions:
        env = {p.name: p.ty for p in fn.params}
        fix_stmts(fn.body, env)
    return prog
