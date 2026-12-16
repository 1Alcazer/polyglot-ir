"""Seeded differential fuzzer across all 5 languages + multi-hop round-trips."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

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
)
from ir.typecheck import typecheck
from verify.compiler_runner import compile_and_verify_program
from verify.roundtrip import run_multihop_roundtrip


def generate_random_program(seed: int) -> Program:
    """Generate a deterministic, non-trivial valid Typed-IR program from `seed`."""
    rng = random.Random(seed)
    structs: list[StructDef] = []
    funcs: list[FuncDef] = []

    # 1. Generate 1 or 2 structs
    s_rec = StructDef(
        "Item",
        [
            Param("id", INT_TYPE),
            Param("weight", FLOAT_TYPE),
            Param("label", STR_TYPE),
            Param("active", BOOL_TYPE),
        ],
    )
    structs.append(s_rec)

    s_bag = StructDef(
        "Bag",
        [
            Param("tag", STR_TYPE),
            Param("nums", ListType(INT_TYPE)),
        ],
    )
    structs.append(s_bag)

    # 2. Recursive helper function with edge-case arithmetic
    rec_base = rng.randint(1, 3)
    rec_step = rng.randint(1, 5)
    funcs.append(
        FuncDef(
            "rec_calc",
            [Param("n", INT_TYPE), Param("acc", INT_TYPE)],
            INT_TYPE,
            [
                IfStmt(
                    BinOp(BinOpKind.LE, VarExpr("n"), IntLit(0)),
                    [ReturnStmt(VarExpr("acc"))],
                ),
                IfStmt(
                    BinOp(BinOpKind.EQ, BinOp(BinOpKind.MOD, VarExpr("n"), IntLit(2)), IntLit(0)),
                    [
                        ReturnStmt(
                            CallExpr(
                                "rec_calc",
                                [
                                    BinOp(BinOpKind.SUB, VarExpr("n"), IntLit(1)),
                                    BinOp(BinOpKind.ADD, VarExpr("acc"), BinOp(BinOpKind.MUL, VarExpr("n"), IntLit(rec_step))),
                                ],
                            )
                        )
                    ],
                ),
                ReturnStmt(
                    CallExpr(
                        "rec_calc",
                        [
                            BinOp(BinOpKind.SUB, VarExpr("n"), IntLit(1)),
                            BinOp(BinOpKind.ADD, VarExpr("acc"), IntLit(rec_base)),
                        ],
                    )
                ),
            ],
        )
    )

    # 3. INOUT mutator helper operating on Bag & Item list
    funcs.append(
        FuncDef(
            "mutate_bag",
            [
                Param("b", StructType("Bag"), ParamMode.INOUT),
                Param("delta", INT_TYPE),
                Param("suffix", STR_TYPE),
            ],
            VOID_TYPE,
            [
                AssignStmt(
                    FieldLValue(VarLValue("b"), "tag"),
                    BinOp(BinOpKind.ADD, FieldAccess(VarExpr("b"), "tag"), VarExpr("suffix")),
                ),
                ExprStmt(
                    BuiltinExpr(
                        BuiltinKind.LIST_PUSH,
                        [FieldAccess(VarExpr("b"), "nums"), VarExpr("delta")],
                    )
                ) if False else VarDecl("tmp_nums", ListType(INT_TYPE), FieldAccess(VarExpr("b"), "nums")),
                ExprStmt(BuiltinExpr(BuiltinKind.LIST_PUSH, [VarExpr("tmp_nums"), VarExpr("delta")])),
                AssignStmt(FieldLValue(VarLValue("b"), "nums"), VarExpr("tmp_nums")),
            ],
        )
    )

    # Actually let's also add a direct list INOUT mutator (exercises &mut Vec<T>)
    funcs.append(
        FuncDef(
            "append_scaled",
            [
                Param("xs", ListType(INT_TYPE), ParamMode.INOUT),
                Param("val", INT_TYPE),
            ],
            VOID_TYPE,
            [
                ExprStmt(
                    BuiltinExpr(
                        BuiltinKind.LIST_PUSH,
                        [VarExpr("xs"), BinOp(BinOpKind.ADD, VarExpr("val"), BuiltinExpr(BuiltinKind.LIST_LEN, [VarExpr("xs")]))],
                    )
                )
            ],
        )
    )

    # 4. Build randomized main() body
    body: list[Stmt] = []

    # Randomized integers & division edge cases (avoid zero divisor!)
    a = rng.randint(-50, 50)
    b = rng.choice([-7, -5, -3, 2, 3, 5, 7, 9])
    body.append(VarDecl("a", INT_TYPE, IntLit(a)))
    body.append(VarDecl("b", INT_TYPE, IntLit(b)))
    body.append(VarDecl("q_trunc", INT_TYPE, BinOp(BinOpKind.IDIV, VarExpr("a"), VarExpr("b"))))
    body.append(VarDecl("q_floor", INT_TYPE, BinOp(BinOpKind.FLOOR_DIV, VarExpr("a"), VarExpr("b"))))
    body.append(VarDecl("rem", INT_TYPE, BinOp(BinOpKind.MOD, VarExpr("a"), VarExpr("b"))))
    body.append(PrintStmt([VarExpr("q_trunc"), VarExpr("q_floor"), VarExpr("rem")]))

    # Randomized floats & math builtins
    f1 = round(rng.uniform(0.5, 25.0), 3)
    f2 = round(rng.uniform(0.5, 10.0), 3)
    body.append(VarDecl("fx", FLOAT_TYPE, FloatLit(f1)))
    body.append(VarDecl("fy", FLOAT_TYPE, FloatLit(f2)))
    body.append(
        VarDecl(
            "f_res",
            FLOAT_TYPE,
            BinOp(
                BinOpKind.FDIV,
                BuiltinExpr(BuiltinKind.SQRT, [BinOp(BinOpKind.ADD, VarExpr("fx"), VarExpr("fy"))]),
                FloatLit(2.0),
            ),
        )
    )
    body.append(
        PrintStmt([
            VarExpr("f_res"),
            BuiltinExpr(BuiltinKind.FLOOR, [VarExpr("f_res")]),
            BuiltinExpr(BuiltinKind.CEIL, [VarExpr("f_res")]),
            BuiltinExpr(BuiltinKind.ABS, [BinOp(BinOpKind.SUB, VarExpr("fy"), VarExpr("fx"))]),
        ])
    )

    # Randomized strings & builtins
    words = [rng.choice(["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]) for _ in range(rng.randint(2, 4))]
    raw_str = "  " + ",".join(words) + "  "
    body.append(VarDecl("s", STR_TYPE, StrLit(raw_str)))
    body.append(VarDecl("s_clean", STR_TYPE, BuiltinExpr(BuiltinKind.STR_UPPER, [BuiltinExpr(BuiltinKind.STR_TRIM, [VarExpr("s")])])))
    body.append(VarDecl("parts", ListType(STR_TYPE), BuiltinExpr(BuiltinKind.STR_SPLIT, [VarExpr("s_clean"), StrLit(",")])))
    body.append(
        VarDecl(
            "joined",
            STR_TYPE,
            BuiltinExpr(
                BuiltinKind.STR_REPLACE,
                [
                    BuiltinExpr(BuiltinKind.STR_JOIN, [VarExpr("parts"), StrLit("|")]),
                    StrLit("A"),
                    StrLit("@"),
                ],
            ),
        )
    )
    body.append(
        PrintStmt([
            VarExpr("joined"),
            BuiltinExpr(BuiltinKind.STR_LEN, [VarExpr("joined")]),
            BuiltinExpr(BuiltinKind.STR_CONTAINS, [VarExpr("joined"), StrLit("|")]),
            BuiltinExpr(BuiltinKind.STR_SUBSTR, [VarExpr("joined"), IntLit(0), IntLit(4)]),
            BuiltinExpr(BuiltinKind.STR_CHAR_AT, [VarExpr("joined"), IntLit(1)]),
        ])
    )

    # Randomized list + value-copy + INOUT + slice + pop + for-range (positive & negative step)
    init_nums = [rng.randint(-20, 20) for _ in range(rng.randint(3, 6))]
    body.append(VarDecl("nums", ListType(INT_TYPE), ListLit([IntLit(x) for x in init_nums])))
    body.append(VarDecl("nums_copy", ListType(INT_TYPE), VarExpr("nums")))
    for _ in range(rng.randint(2, 4)):
        body.append(ExprStmt(CallExpr("append_scaled", [VarExpr("nums"), IntLit(rng.randint(-10, 10))])))
    body.append(AssignStmt(IndexLValue(VarLValue("nums_copy"), IntLit(0)), IntLit(777)))
    body.append(VarDecl("popped", INT_TYPE, BuiltinExpr(BuiltinKind.LIST_POP, [VarExpr("nums_copy")])))
    body.append(VarDecl("sliced", ListType(INT_TYPE), BuiltinExpr(BuiltinKind.LIST_SLICE, [VarExpr("nums"), IntLit(1), IntLit(4)])))
    body.append(
        PrintStmt([
            VarExpr("nums"),
            VarExpr("nums_copy"),
            VarExpr("popped"),
            VarExpr("sliced"),
            BinOp(BinOpKind.EQ, VarExpr("nums"), VarExpr("nums_copy")),
            BuiltinExpr(BuiltinKind.LIST_CONTAINS, [VarExpr("nums_copy"), IntLit(777)]),
        ])
    )

    # Loops: ForRange (forward & backward step) + break/continue + while
    lo = rng.randint(0, 3)
    hi = rng.randint(6, 12)
    step = rng.randint(1, 3)
    skip_val = rng.randint(lo, hi)
    stop_val = rng.randint(hi - 2, hi + 2)
    body.append(VarDecl("loop_acc", INT_TYPE, IntLit(0)))
    body.append(
        ForRangeStmt(
            "idx",
            IntLit(lo),
            IntLit(hi),
            inclusive=rng.choice([True, False]),
            step=IntLit(step),
            body=[
                IfStmt(BinOp(BinOpKind.EQ, VarExpr("idx"), IntLit(skip_val)), [ContinueStmt()]),
                IfStmt(BinOp(BinOpKind.GT, VarExpr("idx"), IntLit(stop_val)), [BreakStmt()]),
                AugAssignStmt(VarLValue("loop_acc"), BinOpKind.ADD, VarExpr("idx")),
            ],
        )
    )
    # Countdown loop with negative step
    body.append(
        ForRangeStmt(
            "rev",
            IntLit(10),
            IntLit(0),
            inclusive=True,
            step=IntLit(-rng.randint(2, 4)),
            body=[
                AugAssignStmt(VarLValue("loop_acc"), BinOpKind.ADD, VarExpr("rev")),
            ],
        )
    )
    # While loop
    body.append(VarDecl("w", INT_TYPE, IntLit(rng.randint(2, 6))))
    body.append(
        WhileStmt(
            BinOp(BinOpKind.GT, VarExpr("w"), IntLit(0)),
            [
                AugAssignStmt(VarLValue("loop_acc"), BinOpKind.ADD, VarExpr("w")),
                AugAssignStmt(VarLValue("w"), BinOpKind.SUB, IntLit(1)),
            ],
        )
    )
    body.append(PrintStmt([VarExpr("loop_acc"), CallExpr("rec_calc", [IntLit(rng.randint(4, 9)), IntLit(0)])]))

    # Maps: str->int and int->bool, sorted iteration, remove, get_or, has_key, keys
    m_keys = rng.sample(["k1", "k2", "k3", "k4", "k5"], 3)
    body.append(
        VarDecl(
            "scores",
            MapType(STR_TYPE, INT_TYPE),
            MapLit([(StrLit(k), IntLit(rng.randint(1, 50))) for k in m_keys]),
        )
    )
    body.append(AssignStmt(IndexLValue(VarLValue("scores"), StrLit("z_extra")), IntLit(rng.randint(10, 99))))
    body.append(AugAssignStmt(IndexLValue(VarLValue("scores"), StrLit(m_keys[0])), BinOpKind.ADD, IntLit(5)))
    body.append(ExprStmt(BuiltinExpr(BuiltinKind.MAP_REMOVE, [VarExpr("scores"), StrLit(m_keys[1])])))
    body.append(
        ForEachStmt(
            "mv",
            "mk",
            VarExpr("scores"),
            [PrintStmt([VarExpr("mk"), VarExpr("mv")])],
        )
    )
    body.append(
        PrintStmt([
            BuiltinExpr(BuiltinKind.MAP_KEYS, [VarExpr("scores")]),
            BuiltinExpr(BuiltinKind.MAP_HAS, [VarExpr("scores"), StrLit(m_keys[1])]),
            BuiltinExpr(BuiltinKind.MAP_GET_OR, [VarExpr("scores"), StrLit("missing"), IntLit(-999)]),
            BuiltinExpr(BuiltinKind.MAP_LEN, [VarExpr("scores")]),
        ])
    )

    # Structs + INOUT struct mutation + value copy
    body.append(
        VarDecl(
            "it",
            StructType("Item"),
            StructLit(
                "Item",
                [
                    ("id", IntLit(rng.randint(1, 100))),
                    ("weight", FloatLit(round(rng.uniform(1.0, 9.9), 2))),
                    ("label", StrLit(rng.choice(["ok", "hi", "go"]))),
                    ("active", BoolLit(rng.choice([True, False]))),
                ],
            ),
        )
    )
    body.append(
        VarDecl(
            "bag",
            StructType("Bag"),
            StructLit("Bag", [("tag", StrLit("init")), ("nums", ListLit([IntLit(1), IntLit(2)]))]),
        )
    )
    body.append(VarDecl("bag_copy", StructType("Bag"), VarExpr("bag")))
    body.append(ExprStmt(CallExpr("mutate_bag", [VarExpr("bag"), IntLit(rng.randint(10, 99)), StrLit("_v2")])))
    body.append(PrintStmt([VarExpr("it"), VarExpr("bag"), VarExpr("bag_copy"), BinOp(BinOpKind.NE, VarExpr("bag"), VarExpr("bag_copy"))]))

    funcs.append(FuncDef("main", [], VOID_TYPE, body))
    return typecheck(Program(structs=structs, functions=funcs), infer_inout=False)


@dataclass
class FuzzSummary:
    total_seeds: int
    passed_seeds: int
    failed_seeds: list[tuple[int, str]] = field(default_factory=list)


def run_differential_fuzz(
    num_seeds: int = 20,
    start_seed: int = 1,
    roundtrip_every: int = 4,
) -> FuzzSummary:
    """Run differential compilation + execution across all 5 targets, plus periodic 5-hop round-trips."""
    passed = 0
    failures: list[tuple[int, str]] = []

    for i in range(num_seeds):
        seed = start_seed + i
        prog = generate_random_program(seed)
        mres = compile_and_verify_program(prog)
        if not mres.all_passed:
            failures.append((seed, "; ".join(mres.diagnostics)))
            continue

        if roundtrip_every > 0 and (i % roundtrip_every == 0):
            py_src = mres.results["python"].source
            rt = run_multihop_roundtrip(
                py_src,
                initial_lang="python",
                chain=("python", "rust", "cpp", "js", "c", "python"),
            )
            if not rt.passed:
                failures.append((seed, f"roundtrip failed: {rt.error}"))
                continue
            if rt.canonical_stdout != mres.canonical_stdout:
                failures.append((seed, "roundtrip stdout diverged from matrix baseline"))
                continue

        passed += 1

    return FuzzSummary(total_seeds=num_seeds, passed_seeds=passed, failed_seeds=failures)
