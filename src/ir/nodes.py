"""Universal Typed Intermediate Representation (IR) nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ir.errors import SourceSpan


class PrimKind(str, Enum):
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STR = "str"
    VOID = "void"


class IRType:
    """Base class for all IR types."""

    def is_copy(self) -> bool:
        return False

    def is_compound(self) -> bool:
        return False

    def is_numeric(self) -> bool:
        return False

    def is_valid_map_key(self) -> bool:
        return False


@dataclass(frozen=True)
class PrimType(IRType):
    kind: PrimKind

    def is_copy(self) -> bool:
        return self.kind in (PrimKind.INT, PrimKind.FLOAT, PrimKind.BOOL, PrimKind.VOID)

    def is_numeric(self) -> bool:
        return self.kind in (PrimKind.INT, PrimKind.FLOAT)

    def is_valid_map_key(self) -> bool:
        return self.kind in (PrimKind.INT, PrimKind.STR, PrimKind.BOOL)

    def __str__(self) -> str:
        return self.kind.value


INT_TYPE = PrimType(PrimKind.INT)
FLOAT_TYPE = PrimType(PrimKind.FLOAT)
BOOL_TYPE = PrimType(PrimKind.BOOL)
STR_TYPE = PrimType(PrimKind.STR)
VOID_TYPE = PrimType(PrimKind.VOID)


@dataclass(frozen=True)
class ListType(IRType):
    elem: IRType

    def is_compound(self) -> bool:
        return True

    def __str__(self) -> str:
        return f"list[{self.elem}]"


@dataclass(frozen=True)
class MapType(IRType):
    key: IRType
    val: IRType

    def is_compound(self) -> bool:
        return True

    def __str__(self) -> str:
        return f"map[{self.key}, {self.val}]"


@dataclass(frozen=True)
class StructType(IRType):
    name: str

    def is_compound(self) -> bool:
        return True

    def __str__(self) -> str:
        return self.name


class ParamMode(str, Enum):
    IN = "in"
    INOUT = "inout"


class UnaryOpKind(str, Enum):
    NEG = "-"
    NOT = "!"


class BinOpKind(str, Enum):
    ADD = "+"
    SUB = "-"
    MUL = "*"
    IDIV = "//"      # Truncating integer division (matches C/C++/Rust /)
    FDIV = "/"       # Floating-point division -> float
    FLOOR_DIV = "f//" # Floor division (Python //)
    MOD = "%"        # Truncating integer remainder (matches C/C++/Rust/JS %)
    EQ = "=="
    NE = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="
    AND = "&&"
    OR = "||"


class BuiltinKind(str, Enum):
    # List ops
    LIST_PUSH = "push"
    LIST_POP = "pop"
    LIST_LEN = "list_len"
    LIST_CONTAINS = "list_contains"
    LIST_SLICE = "list_slice"
    # Map ops
    MAP_HAS = "map_has"
    MAP_REMOVE = "map_remove"
    MAP_LEN = "map_len"
    MAP_KEYS = "map_keys"
    MAP_GET_OR = "map_get_or"
    # String ops
    STR_LEN = "str_len"
    STR_SUBSTR = "str_substr"
    STR_CONTAINS = "str_contains"
    STR_UPPER = "str_upper"
    STR_LOWER = "str_lower"
    STR_TRIM = "str_trim"
    STR_SPLIT = "str_split"
    STR_JOIN = "str_join"
    STR_REPLACE = "str_replace"
    STR_CHAR_AT = "str_char_at"
    # Math & Conversions
    ABS = "abs"
    MIN = "min"
    MAX = "max"
    SQRT = "sqrt"
    FLOOR = "floor"
    CEIL = "ceil"
    TO_INT = "to_int"
    TO_FLOAT = "to_float"
    TO_STR = "to_str"


# ---------- Expressions ----------

@dataclass
class Expr:
    span: SourceSpan | None = field(default=None, kw_only=True, repr=False)
    ty: IRType | None = field(default=None, kw_only=True, repr=False)


@dataclass
class IntLit(Expr):
    value: int


@dataclass
class FloatLit(Expr):
    value: float


@dataclass
class BoolLit(Expr):
    value: bool


@dataclass
class StrLit(Expr):
    value: str


@dataclass
class VarExpr(Expr):
    name: str


@dataclass
class ListLit(Expr):
    elems: list[Expr]
    explicit_elem_type: IRType | None = None


@dataclass
class MapLit(Expr):
    entries: list[tuple[Expr, Expr]]
    explicit_key_type: IRType | None = None
    explicit_val_type: IRType | None = None


@dataclass
class StructLit(Expr):
    struct_name: str
    fields: list[tuple[str, Expr]]


@dataclass
class FieldAccess(Expr):
    obj: Expr
    field_name: str


@dataclass
class IndexAccess(Expr):
    obj: Expr
    index: Expr


@dataclass
class UnaryOp(Expr):
    op: UnaryOpKind
    operand: Expr


@dataclass
class BinOp(Expr):
    op: BinOpKind
    left: Expr
    right: Expr


@dataclass
class CallExpr(Expr):
    func: str
    args: list[Expr]


@dataclass
class BuiltinExpr(Expr):
    op: BuiltinKind
    args: list[Expr]


# ---------- LValues ----------

@dataclass
class LValue:
    span: SourceSpan | None = field(default=None, kw_only=True, repr=False)
    ty: IRType | None = field(default=None, kw_only=True, repr=False)


@dataclass
class VarLValue(LValue):
    name: str


@dataclass
class FieldLValue(LValue):
    target: LValue
    field_name: str


@dataclass
class IndexLValue(LValue):
    target: LValue
    index: Expr


def lvalue_root_name(lv: LValue) -> str:
    if isinstance(lv, VarLValue):
        return lv.name
    if isinstance(lv, (FieldLValue, IndexLValue)):
        return lvalue_root_name(lv.target)
    raise AssertionError(f"Unknown LValue: {lv}")


def expr_root_var(expr: Expr) -> str | None:
    if isinstance(expr, VarExpr):
        return expr.name
    if isinstance(expr, (FieldAccess, IndexAccess)):
        return expr_root_var(expr.obj)
    return None


def expr_mentions_var(expr: Expr, name: str) -> bool:
    if isinstance(expr, VarExpr):
        return expr.name == name
    if isinstance(expr, (IntLit, FloatLit, BoolLit, StrLit)):
        return False
    if isinstance(expr, ListLit):
        return any(expr_mentions_var(e, name) for e in expr.elems)
    if isinstance(expr, MapLit):
        return any(expr_mentions_var(k, name) or expr_mentions_var(v, name) for k, v in expr.entries)
    if isinstance(expr, StructLit):
        return any(expr_mentions_var(v, name) for _, v in expr.fields)
    if isinstance(expr, FieldAccess):
        return expr_mentions_var(expr.obj, name)
    if isinstance(expr, IndexAccess):
        return expr_mentions_var(expr.obj, name) or expr_mentions_var(expr.index, name)
    if isinstance(expr, UnaryOp):
        return expr_mentions_var(expr.operand, name)
    if isinstance(expr, BinOp):
        return expr_mentions_var(expr.left, name) or expr_mentions_var(expr.right, name)
    if isinstance(expr, (CallExpr, BuiltinExpr)):
        return any(expr_mentions_var(a, name) for a in expr.args)
    return False


# ---------- Statements ----------

@dataclass
class Stmt:
    span: SourceSpan | None = field(default=None, kw_only=True, repr=False)


@dataclass
class VarDecl(Stmt):
    name: str
    ty: IRType | None
    init: Expr
    mutable: bool = True


@dataclass
class AssignStmt(Stmt):
    target: LValue
    value: Expr


@dataclass
class AugAssignStmt(Stmt):
    target: LValue
    op: BinOpKind
    value: Expr


@dataclass
class IfStmt(Stmt):
    cond: Expr
    then_body: list[Stmt]
    else_body: list[Stmt] = field(default_factory=list)


@dataclass
class WhileStmt(Stmt):
    cond: Expr
    body: list[Stmt]


@dataclass
class ForRangeStmt(Stmt):
    var: str
    start: Expr
    end: Expr
    inclusive: bool
    step: Expr | None
    body: list[Stmt]


@dataclass
class ForEachStmt(Stmt):
    var: str
    key_var: str | None  # non-None when iterating map as (k, v)
    iterable: Expr
    body: list[Stmt]


@dataclass
class BreakStmt(Stmt):
    pass


@dataclass
class ContinueStmt(Stmt):
    pass


@dataclass
class ReturnStmt(Stmt):
    value: Expr | None = None


@dataclass
class ExprStmt(Stmt):
    expr: Expr


@dataclass
class PrintStmt(Stmt):
    args: list[Expr]


# ---------- Top-Level Program ----------

@dataclass
class Param:
    name: str
    ty: IRType
    mode: ParamMode = ParamMode.IN
    span: SourceSpan | None = field(default=None, kw_only=True, repr=False)


@dataclass
class StructDef:
    name: str
    fields: list[Param]
    span: SourceSpan | None = field(default=None, kw_only=True, repr=False)


@dataclass
class FuncDef:
    name: str
    params: list[Param]
    return_type: IRType
    body: list[Stmt]
    span: SourceSpan | None = field(default=None, kw_only=True, repr=False)


@dataclass
class Program:
    structs: list[StructDef] = field(default_factory=list)
    functions: list[FuncDef] = field(default_factory=list)
