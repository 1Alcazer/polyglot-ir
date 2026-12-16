"""Natural-English VibeLang frontend -> Universal Typed IR."""

from __future__ import annotations

import re
from dataclasses import dataclass

from frontends.poly import PendingContains, PendingLen, PendingSlice, resolve_poly_builtins
from ir.errors import LexError, ParseError, SourceSpan, UnsupportedFeatureError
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
)


@dataclass(frozen=True)
class _VTok:
    kind: str  # WORD, INT, FLOAT, STR, OP, PUNCT, NEWLINE, EOF
    value: str
    span: SourceSpan

    @property
    def low(self) -> str:
        return self.value.lower() if self.kind == "WORD" else self.value


class _VibeLexer:
    """Line-preserving tokenizer for forgiving natural-English VibeLang."""

    def __init__(self, source: str, filename: str = "<vibe>") -> None:
        self.src = source
        self.filename = filename
        self.pos = 0
        self.line = 1
        self.col = 1

    def _sp(self) -> SourceSpan:
        return SourceSpan(self.line, self.col, self.filename)

    def _peek(self, off: int = 0) -> str:
        i = self.pos + off
        return self.src[i] if i < len(self.src) else ""

    def _adv(self, n: int = 1) -> str:
        s = self.src[self.pos : self.pos + n]
        for c in s:
            if c == "\n":
                self.line += 1
                self.col = 1
            else:
                self.col += 1
        self.pos += n
        return s

    def tokenize(self) -> list[tuple[int, list[_VTok]]]:
        """Return list of (indent_spaces, tokens_on_line) for non-empty lines."""
        lines_out: list[tuple[int, list[_VTok]]] = []
        for raw_line in self.src.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("//"):
                self.line += 1
                self.col = 1
                continue
            indent = len(raw_line) - len(raw_line.lstrip(" \t"))
            # Expand tabs as 4 spaces
            indent_cols = 0
            for ch in raw_line[:indent]:
                indent_cols += 4 if ch == "\t" else 1
            toks = self._tok_line(raw_line[indent:], indent + 1)
            if toks:
                lines_out.append((indent_cols, toks))
            self.line += 1
            self.col = 1
        return lines_out

    def _tok_line(self, line: str, start_col: int) -> list[_VTok]:
        toks: list[_VTok] = []
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch in " \t\r":
                i += 1
                continue
            if ch == "#" or (ch == "/" and i + 1 < n and line[i + 1] == "/"):
                break
            sp = SourceSpan(self.line, start_col + i, self.filename)
            if ch in ('"', "'"):
                q = ch
                i += 1
                buf: list[str] = []
                closed = False
                while i < n:
                    c = line[i]
                    if c == q:
                        i += 1
                        closed = True
                        break
                    if c == "\\" and i + 1 < n:
                        i += 1
                        esc = line[i]
                        buf.append({"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'"}.get(esc, esc))
                        i += 1
                    else:
                        buf.append(c)
                        i += 1
                if not closed:
                    raise LexError("Unterminated string literal in VibeLang", sp)
                toks.append(_VTok("STR", "".join(buf), sp))
                continue
            if ch.isdigit():
                j = i
                is_f = False
                while j < n and (line[j].isdigit() or line[j] == "_"):
                    j += 1
                if j < n and line[j] == "." and j + 1 < n and line[j + 1].isdigit():
                    is_f = True
                    j += 1
                    while j < n and (line[j].isdigit() or line[j] == "_"):
                        j += 1
                num = line[i:j].replace("_", "")
                toks.append(_VTok("FLOAT" if is_f else "INT", num, sp))
                i = j
                continue
            if ch.isalpha() or ch == "_":
                j = i
                while j < n and (line[j].isalnum() or line[j] == "_"):
                    j += 1
                toks.append(_VTok("WORD", line[i:j], sp))
                i = j
                continue
            # Two-char ops
            two = line[i : i + 2]
            if two in ("==", "!=", "<=", ">=", "//", "->", "..", "+=", "-=", "*=", "/=", "%="):
                toks.append(_VTok("OP", two, sp))
                i += 2
                continue
            if ch in "(){}[],:;.":
                toks.append(_VTok("PUNCT", ch, sp))
                i += 1
                continue
            if ch in "+-*/%<>=!":
                toks.append(_VTok("OP", ch, sp))
                i += 1
                continue
            raise LexError(f"Unexpected character {ch!r} in VibeLang", sp)

        # Strip optional trailing sentence period unless preceded by something needing it (it's at end of line)
        if toks and toks[-1].kind == "PUNCT" and toks[-1].value == ".":
            toks.pop()
        return toks


class _LineCursor:
    """Cursor over tokens on a single line."""

    def __init__(self, toks: list[_VTok], span: SourceSpan) -> None:
        self.toks = toks
        self.idx = 0
        self.eof_tok = _VTok("EOF", "", span)

    def peek(self, off: int = 0) -> _VTok:
        j = self.idx + off
        return self.toks[j] if j < len(self.toks) else self.eof_tok

    def at_end(self) -> bool:
        return self.idx >= len(self.toks)

    def at_word(self, *words: str) -> bool:
        t = self.peek()
        return t.kind == "WORD" and t.low in words

    def at(self, kind: str, val: str | None = None) -> bool:
        t = self.peek()
        if t.kind != kind:
            return False
        if val is None:
            return True
        return t.low == val.lower() if kind == "WORD" else t.value == val

    def advance(self) -> _VTok:
        t = self.peek()
        if self.idx < len(self.toks):
            self.idx += 1
        return t

    def match_word(self, *words: str) -> _VTok | None:
        if self.at_word(*words):
            return self.advance()
        return None

    def match(self, kind: str, val: str | None = None) -> _VTok | None:
        if self.at(kind, val):
            return self.advance()
        return None

    def skip_fillers(self, *words: str) -> None:
        while self.at_word(*words):
            self.advance()

    def expect_word_any(self, *words: str) -> _VTok:
        t = self.peek()
        if not self.at_word(*words):
            raise ParseError(f"Expected one of {words}, got {t.value!r}", t.span)
        return self.advance()

    def expect(self, kind: str, val: str | None = None) -> _VTok:
        t = self.peek()
        if not self.at(kind, val):
            raise ParseError(f"Expected {kind}({val!r}), got {t.kind}({t.value!r})", t.span)
        return self.advance()

    def rest_words(self) -> list[str]:
        return [t.low for t in self.toks[self.idx :]]


_FILLER_WORDS = ("please", "now", "let's", "lets", "we", "want", "to", "just")


class VibeFrontend:
    """Forgiving natural-English VibeLang parser -> Polyglot-IR."""

    def __init__(self, source: str, filename: str = "<vibe>") -> None:
        self.lines = _VibeLexer(source, filename).tokenize()
        self.filename = filename
        self.line_idx = 0
        self.struct_names: set[str] = set()
        self.struct_fields: dict[str, list[str]] = {}
        self.scopes: list[set[str]] = []
        self.rep_counter = 0

    def parse(self) -> Program:
        structs: list[StructDef] = []
        functions: list[FuncDef] = []
        top_stmts: list[Stmt] = []
        self.scopes = [set()]

        while self.line_idx < len(self.lines):
            indent, toks = self.lines[self.line_idx]
            cur = _LineCursor(toks, toks[0].span)
            # Strip polite conversational prefixes
            if cur.at_word("please", "now"):
                cur.advance()

            if self._looks_like_struct_header(cur):
                sdef = self._parse_struct(indent, cur)
                self.struct_names.add(sdef.name)
                self.struct_fields[sdef.name] = [f.name for f in sdef.fields]
                structs.append(sdef)
                continue

            if self._looks_like_func_header(cur):
                functions.append(self._parse_func(indent, cur))
                continue

            if cur.at_word("program", "main") and (
                len(toks) == 1 or (len(toks) == 2 and toks[1].value == ":")
            ):
                self.line_idx += 1
                self.scopes.append(set())
                body = self._parse_block(indent)
                self.scopes.pop()
                top_stmts.extend(body)
                continue

            top_stmts.extend(self._parse_stmt_at_current())

        if top_stmts:
            if any(f.name == "main" for f in functions):
                raise ParseError("Cannot have both top-level statements and a 'main' function", top_stmts[0].span)
            functions.append(FuncDef("main", [], VOID_TYPE, top_stmts))

        return resolve_poly_builtins(Program(structs=structs, functions=functions))

    def _looks_like_struct_header(self, cur: _LineCursor) -> bool:
        words = [t.low for t in cur.toks[:5] if t.kind == "WORD"]
        if not words:
            return False
        if words[0] in ("struct", "record", "type"):
            return True
        if words[0] in ("define", "create", "make") and any(w in words[1:4] for w in ("struct", "record", "type")):
            return True
        return False

    def _looks_like_func_header(self, cur: _LineCursor) -> bool:
        words = [t.low for t in cur.toks[:6] if t.kind == "WORD"]
        if not words:
            return False
        if words[0] in ("function", "fn", "def", "func", "procedure"):
            return True
        if words[0] in ("define", "create", "make") and any(w in words[1:4] for w in ("function", "fn", "func", "procedure")):
            return True
        if words[0] == "to" and len(words) >= 2 and words[1] in ("compute", "calculate", "run", "do", "make", "find"):
            return True
        return False

    def _parse_type_phrase(self, cur: _LineCursor) -> IRType:
        cur.skip_fillers("a", "an", "the")
        t = cur.peek()
        if cur.match_word("int", "integer", "integers", "whole"):
            if t.low == "whole":
                cur.match_word("number", "numbers")
            return INT_TYPE
        if cur.match_word("float", "floats", "decimal", "decimals", "real", "double"):
            cur.match_word("number", "numbers")
            return FLOAT_TYPE
        if cur.match_word("bool", "boolean", "flag"):
            return BOOL_TYPE
        if cur.match_word("str", "string", "strings", "text"):
            return STR_TYPE
        if cur.match_word("void", "nothing", "none"):
            return VOID_TYPE
        if cur.match_word("list", "array"):
            if cur.match("PUNCT", "["):
                el = self._parse_type_phrase(cur)
                cur.expect("PUNCT", "]")
                return ListType(el)
            cur.match_word("of")
            return ListType(self._parse_type_phrase(cur))
        if cur.match_word("map", "dict", "dictionary"):
            if cur.match("PUNCT", "["):
                k = self._parse_type_phrase(cur)
                cur.expect("PUNCT", ",")
                v = self._parse_type_phrase(cur)
                cur.expect("PUNCT", "]")
                return MapType(k, v)
            cur.match_word("from", "of")
            k = self._parse_type_phrase(cur)
            cur.expect_word_any("to")
            v = self._parse_type_phrase(cur)
            return MapType(k, v)
        if t.kind == "WORD" and t.value in self.struct_names:
            cur.advance()
            return StructType(t.value)
        if t.kind == "WORD":
            # Forward-referenced struct name
            cur.advance()
            return StructType(t.value)
        raise ParseError(f"Expected type phrase, got {t.value!r}", t.span)

    def _parse_struct(self, base_indent: int, cur: _LineCursor) -> StructDef:
        sp = cur.peek().span
        cur.match_word("define", "create", "make")
        cur.skip_fillers("a", "an", "the")
        cur.match_word("struct", "record", "type")
        cur.match_word("called", "named")
        name = cur.expect("WORD").value
        fields: list[Param] = []

        # Inline fields: `with x as int and y as int` or `has x (int), y (int)`
        if cur.match_word("with", "has", "containing"):
            while not cur.at_end() and not cur.at("PUNCT", ":"):
                cur.skip_fillers("a", "an", "the")
                fname = cur.expect("WORD").value
                if cur.match("PUNCT", "("):
                    fty = self._parse_type_phrase(cur)
                    cur.expect("PUNCT", ")")
                else:
                    cur.match_word("as", "is", "of")
                    cur.match("PUNCT", ":")
                    fty = self._parse_type_phrase(cur)
                fields.append(Param(fname, fty, span=sp))
                if not (cur.match("PUNCT", ",") or cur.match_word("and")):
                    break

        has_colon = cur.match("PUNCT", ":") is not None
        has_brace = cur.match("PUNCT", "{") is not None
        self.line_idx += 1

        if has_colon or has_brace or (self.line_idx < len(self.lines) and self.lines[self.line_idx][0] > base_indent):
            while self.line_idx < len(self.lines):
                ind, toks = self.lines[self.line_idx]
                if toks[0].low in ("end", "done", "}") or (len(toks) >= 2 and toks[0].low == "end" and toks[1].low in ("struct", "record", "type")):
                    self.line_idx += 1
                    break
                if not has_brace and ind <= base_indent:
                    break
                fcur = _LineCursor(toks, toks[0].span)
                fname = fcur.expect("WORD").value
                if fcur.match("PUNCT", "("):
                    fty = self._parse_type_phrase(fcur)
                    fcur.expect("PUNCT", ")")
                else:
                    fcur.match_word("as", "is")
                    fcur.match("PUNCT", ":")
                    fty = self._parse_type_phrase(fcur)
                fields.append(Param(fname, fty, span=toks[0].span))
                self.line_idx += 1

        return StructDef(name, fields, span=sp)

    def _parse_func(self, base_indent: int, cur: _LineCursor) -> FuncDef:
        sp = cur.peek().span
        if cur.match_word("to"):
            cur.match_word("compute", "calculate", "run", "do", "make", "find")
        else:
            cur.match_word("define", "create", "make")
            cur.skip_fillers("a", "an", "the")
            cur.match_word("function", "fn", "def", "func", "procedure")
            cur.match_word("called", "named")

        name = cur.expect("WORD").value
        params: list[Param] = []
        ret_ty: IRType = VOID_TYPE

        # Parameters: `(a int, b int)` OR `taking/of/with a as int and b as int`
        if cur.match("PUNCT", "("):
            while not cur.at("PUNCT", ")") and not cur.at_end():
                mode = ParamMode.INOUT if cur.match_word("inout", "mutable") else ParamMode.IN
                pname = cur.expect("WORD").value
                cur.match_word("as", "is")
                cur.match("PUNCT", ":")
                pty = self._parse_type_phrase(cur)
                params.append(Param(pname, pty, mode, span=sp))
                if not (cur.match("PUNCT", ",") or cur.match_word("and")):
                    break
            cur.expect("PUNCT", ")")
        elif cur.match_word("taking", "with", "of"):
            while not cur.at_end() and not cur.at_word("returning", "returns", "giving") and not cur.at("OP", "->") and not cur.at("PUNCT", ":"):
                mode = ParamMode.INOUT if cur.match_word("inout", "mutable") else ParamMode.IN
                pname = cur.expect("WORD").value
                if cur.match("PUNCT", "("):
                    pty = self._parse_type_phrase(cur)
                    cur.expect("PUNCT", ")")
                else:
                    cur.match_word("as", "is")
                    cur.match("PUNCT", ":")
                    pty = self._parse_type_phrase(cur)
                params.append(Param(pname, pty, mode, span=sp))
                if not (cur.match("PUNCT", ",") or cur.match_word("and")):
                    break

        if cur.match("OP", "->") or cur.match_word("returning", "returns", "giving"):
            cur.skip_fillers("a", "an", "the")
            ret_ty = self._parse_type_phrase(cur)

        cur.match("PUNCT", ":")
        cur.match("PUNCT", "{")
        self.line_idx += 1

        self.scopes.append({p.name for p in params})
        body = self._parse_block(base_indent)
        self.scopes.pop()
        return FuncDef(name, params, ret_ty, body, span=sp)

    def _parse_block(self, parent_indent: int) -> list[Stmt]:
        out: list[Stmt] = []
        while self.line_idx < len(self.lines):
            ind, toks = self.lines[self.line_idx]
            if toks[0].low in ("end", "done", "}"):
                self.line_idx += 1
                break
            if toks[0].low in ("else", "otherwise", "elif"):
                break
            if ind <= parent_indent:
                break
            out.extend(self._parse_stmt_at_current())
        return out

    def _is_declared(self, name: str) -> bool:
        return any(name in s for s in self.scopes)

    def _parse_stmt_at_current(self) -> list[Stmt]:
        indent, toks = self.lines[self.line_idx]
        cur = _LineCursor(toks, toks[0].span)
        sp = toks[0].span
        cur.skip_fillers("please", "now")

        # 1. Print / Say / Show / Output
        if cur.match_word("print", "say", "show", "output", "display"):
            args: list[Expr] = []
            if cur.match("PUNCT", "("):
                while not cur.at("PUNCT", ")") and not cur.at_end():
                    args.append(self._parse_expr(cur))
                    if not cur.match("PUNCT", ","):
                        break
                cur.expect("PUNCT", ")")
            else:
                while not cur.at_end():
                    args.append(self._parse_expr(cur))
                    if not (cur.match("PUNCT", ",") or cur.match_word("and")):
                        break
            self.line_idx += 1
            return [PrintStmt(args, span=sp)]

        # 2. Return / Give back
        if cur.match_word("return", "give"):
            cur.match_word("back")
            val = None if cur.at_end() else self._parse_expr(cur)
            self.line_idx += 1
            return [ReturnStmt(val, span=sp)]

        # 3. Break / Continue
        if cur.match_word("break", "stop"):
            cur.match_word("loop")
            self.line_idx += 1
            return [BreakStmt(span=sp)]
        if cur.match_word("continue", "skip"):
            cur.match_word("loop", "iteration")
            self.line_idx += 1
            return [ContinueStmt(span=sp)]

        # 4. If / When
        if cur.at_word("if", "when"):
            return [self._parse_if(indent)]

        # 5. While loop
        if cur.match_word("while"):
            cond = self._parse_expr(cur)
            cur.match_word("do", "then")
            cur.match("PUNCT", ":")
            cur.match("PUNCT", "{")
            self.line_idx += 1
            self.scopes.append(set())
            body = self._parse_block(indent)
            self.scopes.pop()
            return [WhileStmt(cond, body, span=sp)]

        # 6. Repeat N times
        if cur.match_word("repeat"):
            count_expr = self._parse_expr(cur)
            cur.match_word("times")
            cur.match("PUNCT", ":")
            cur.match("PUNCT", "{")
            self.line_idx += 1
            vname = f"_rep_{self.rep_counter}"
            self.rep_counter += 1
            self.scopes.append({vname})
            body = self._parse_block(indent)
            self.scopes.pop()
            return [ForRangeStmt(vname, IntLit(0, span=sp), count_expr, False, None, body, span=sp)]

        # 7. For loops (`for each x in arr`, `for each k, v in m`, `for i from 0 to 10`)
        if cur.match_word("for", "loop"):
            return [self._parse_for(indent, cur, sp)]

        # 8. Natural mutations: add/increase/subtract/decrease/multiply/append/push/remove/delete
        if cur.match_word("add", "increase"):
            # `add 5 to total` / `add x to list nums` / `increase total by 5`
            if toks[0].low == "increase":
                target = self._parse_lvalue(cur)
                cur.expect_word_any("by")
                val = self._parse_expr(cur)
                self.line_idx += 1
                return [AugAssignStmt(target, BinOpKind.ADD, val, span=sp)]
            val = self._parse_expr(cur)
            cur.expect_word_any("to", "onto")
            if cur.match_word("list", "array"):
                tgt_e = self._parse_expr(cur)
                self.line_idx += 1
                return [ExprStmt(BuiltinExpr(BuiltinKind.LIST_PUSH, [tgt_e, val], span=sp), span=sp)]
            # Disambiguate `add X to Y` (aug-assign if Y is numeric var/field, vs push if Y is list)
            tgt = self._parse_lvalue(cur)
            self.line_idx += 1
            return [_PendingAddToStmt(tgt, val, sp)]  # resolved in post-pass!

        if cur.match_word("append", "push"):
            val = self._parse_expr(cur)
            cur.expect_word_any("to", "onto", "into")
            arr = self._parse_expr(cur)
            self.line_idx += 1
            return [ExprStmt(BuiltinExpr(BuiltinKind.LIST_PUSH, [arr, val], span=sp), span=sp)]

        if cur.match_word("remove", "delete"):
            cur.match_word("key")
            k = self._parse_expr(cur)
            cur.expect_word_any("from")
            m = self._parse_expr(cur)
            self.line_idx += 1
            return [ExprStmt(BuiltinExpr(BuiltinKind.MAP_REMOVE, [m, k], span=sp), span=sp)]

        if cur.match_word("subtract", "decrease"):
            if toks[0].low == "decrease":
                target = self._parse_lvalue(cur)
                cur.expect_word_any("by")
                val = self._parse_expr(cur)
            else:
                val = self._parse_expr(cur)
                cur.expect_word_any("from")
                target = self._parse_lvalue(cur)
            self.line_idx += 1
            return [AugAssignStmt(target, BinOpKind.SUB, val, span=sp)]

        if cur.match_word("multiply"):
            target = self._parse_lvalue(cur)
            cur.expect_word_any("by")
            val = self._parse_expr(cur)
            self.line_idx += 1
            return [AugAssignStmt(target, BinOpKind.MUL, val, span=sp)]

        # 9. Variable declarations & assignments: `set x to ...`, `let x be ...`, `create ... called x ...`
        if cur.match_word("create", "make"):
            return [self._parse_create_var(cur, sp)]

        if cur.match_word("set", "let", "var", "const"):
            return [self._parse_set_or_let(cur, sp)]

        # 10. Implicit assignment `x = expr` / `x += expr` or bare expression statement
        expr = self._parse_expr(cur)
        if cur.match("OP", "=") or cur.match_word("to", "be"):
            rhs = self._parse_expr(cur)
            self.line_idx += 1
            lv = self._expr_to_lvalue(expr)
            if isinstance(lv, VarLValue) and not self._is_declared(lv.name):
                self.scopes[-1].add(lv.name)
                return [VarDecl(lv.name, None, rhs, span=sp)]
            return [AssignStmt(lv, rhs, span=sp)]
        for aug, bop in (("+=", BinOpKind.ADD), ("-=", BinOpKind.SUB), ("*=", BinOpKind.MUL), ("//=", BinOpKind.FLOOR_DIV), ("%=", BinOpKind.MOD)):
            if cur.match("OP", aug):
                rhs = self._parse_expr(cur)
                self.line_idx += 1
                return [AugAssignStmt(self._expr_to_lvalue(expr), bop, rhs, span=sp)]

        self.line_idx += 1
        return [ExprStmt(expr, span=sp)]

    def _parse_create_var(self, cur: _LineCursor, sp: SourceSpan) -> Stmt:
        cur.skip_fillers("a", "an", "the")
        is_empty = cur.match_word("empty") is not None
        if cur.match_word("new"):
            # `create a new Point called p with x = 3, y = 4`
            sname = cur.expect("WORD").value
            cur.expect_word_any("called", "named")
            vname = cur.expect("WORD").value
            fields: list[tuple[str, Expr]] = []
            if cur.match_word("with"):
                while not cur.at_end():
                    fn = cur.expect("WORD").value
                    cur.match("OP", "=") or cur.match_word("as", "to")
                    fv = self._parse_expr(cur)
                    fields.append((fn, fv))
                    if not (cur.match("PUNCT", ",") or cur.match_word("and")):
                        break
            self.line_idx += 1
            self.scopes[-1].add(vname)
            return VarDecl(vname, StructType(sname), StructLit(sname, fields, span=sp), span=sp)

        ty = self._parse_type_phrase(cur)
        cur.expect_word_any("called", "named")
        vname = cur.expect("WORD").value
        if is_empty and cur.at_end():
            self.line_idx += 1
            self.scopes[-1].add(vname)
            if isinstance(ty, ListType):
                return VarDecl(vname, ty, ListLit([], explicit_elem_type=ty.elem, span=sp), span=sp)
            if isinstance(ty, MapType):
                return VarDecl(vname, ty, MapLit([], explicit_key_type=ty.key, explicit_val_type=ty.val, span=sp), span=sp)
            raise ParseError(f"'empty' only applies to list or map types, got {ty}", sp)

        cur.match("OP", "=") or cur.match_word("as", "to", "with", "containing", "equal")
        cur.match_word("to")
        init = self._parse_expr(cur)
        self.line_idx += 1
        self.scopes[-1].add(vname)
        return VarDecl(vname, ty, init, span=sp)

    def _parse_set_or_let(self, cur: _LineCursor, sp: SourceSpan) -> Stmt:
        lv = self._parse_lvalue(cur)
        ty: IRType | None = None
        if cur.match("PUNCT", "("):
            ty = self._parse_type_phrase(cur)
            cur.expect("PUNCT", ")")
        elif cur.match("PUNCT", ":"):
            ty = self._parse_type_phrase(cur)
        elif cur.match_word("as"):
            ty = self._parse_type_phrase(cur)
        cur.match("OP", "=") or cur.match_word("to", "be", "equal")
        cur.match_word("to")
        if cur.match_word("a", "an"):
            # `let count be an integer = 0` or `set m to an empty map from str to int`
            if cur.match_word("empty"):
                ty = self._parse_type_phrase(cur)
                self.line_idx += 1
                assert isinstance(lv, VarLValue)
                self.scopes[-1].add(lv.name)
                if isinstance(ty, ListType):
                    return VarDecl(lv.name, ty, ListLit([], explicit_elem_type=ty.elem, span=sp), span=sp)
                if isinstance(ty, MapType):
                    return VarDecl(lv.name, ty, MapLit([], explicit_key_type=ty.key, explicit_val_type=ty.val, span=sp), span=sp)
            else:
                ty = self._parse_type_phrase(cur)
                cur.match("OP", "=") or cur.match_word("equal", "to", "with")
                cur.match_word("to")
        init = self._parse_expr(cur)
        self.line_idx += 1
        if isinstance(lv, VarLValue) and not self._is_declared(lv.name):
            self.scopes[-1].add(lv.name)
            return VarDecl(lv.name, ty, init, span=sp)
        return AssignStmt(lv, init, span=sp)

    def _parse_if(self, base_indent: int) -> IfStmt:
        _, toks = self.lines[self.line_idx]
        cur = _LineCursor(toks, toks[0].span)
        sp = toks[0].span
        cur.skip_fillers("please", "now")
        cur.expect_word_any("if", "when", "elif")
        cond = self._parse_expr(cur)
        cur.match_word("then")
        cur.match("PUNCT", ":")
        cur.match("PUNCT", "{")
        self.line_idx += 1

        self.scopes.append(set())
        then_b = self._parse_block(base_indent)
        self.scopes.pop()

        else_b: list[Stmt] = []
        if self.line_idx < len(self.lines):
            e_ind, e_toks = self.lines[self.line_idx]
            if e_ind == base_indent:
                ecur = _LineCursor(e_toks, e_toks[0].span)
                if ecur.at_word("elif") or (
                    ecur.at_word("else", "otherwise") and len(e_toks) >= 2 and e_toks[1].low in ("if", "when")
                ):
                    if ecur.at_word("else", "otherwise"):
                        ecur.advance()
                        # Rewrite line tokens without leading `else` and parse recursive IfStmt
                        self.lines[self.line_idx] = (e_ind, e_toks[1:])
                    else_b = [self._parse_if(base_indent)]
                elif ecur.match_word("else", "otherwise"):
                    ecur.match("PUNCT", ":")
                    ecur.match("PUNCT", "{")
                    self.line_idx += 1
                    self.scopes.append(set())
                    else_b = self._parse_block(base_indent)
                    self.scopes.pop()
        return IfStmt(cond, then_b, else_b, span=sp)

    def _parse_for(self, base_indent: int, cur: _LineCursor, sp: SourceSpan) -> Stmt:
        cur.match_word("each")
        var1 = cur.expect("WORD").value
        key_var: str | None = None
        if cur.match("PUNCT", ","):
            key_var = var1
            var1 = cur.expect("WORD").value
        if cur.match_word("in"):
            it = self._parse_expr(cur)
            cur.match("PUNCT", ":")
            cur.match("PUNCT", "{")
            self.line_idx += 1
            scope_vars = {var1} | ({key_var} if key_var else set())
            self.scopes.append(scope_vars)
            body = self._parse_block(base_indent)
            self.scopes.pop()
            return ForEachStmt(var1, key_var, it, body, span=sp)

        if cur.match_word("from"):
            start = self._parse_expr(cur)
            inclusive = False
            if cur.match_word("through", "until"):
                inclusive = cur.toks[cur.idx - 1].low == "through"
            else:
                cur.expect_word_any("to")
                if cur.match_word("inclusive"):
                    inclusive = True
            end = self._parse_expr(cur)
            if cur.match_word("inclusive"):
                inclusive = True
            step: Expr | None = None
            if cur.match_word("by", "step"):
                step = self._parse_expr(cur)
            cur.match("PUNCT", ":")
            cur.match("PUNCT", "{")
            self.line_idx += 1
            self.scopes.append({var1})
            body = self._parse_block(base_indent)
            self.scopes.pop()
            return ForRangeStmt(var1, start, end, inclusive, step, body, span=sp)

        raise ParseError("Expected 'in' or 'from' in VibeLang for-loop", sp)

    def _parse_lvalue(self, cur: _LineCursor) -> LValue:
        lv: LValue = VarLValue(cur.expect("WORD").value, span=cur.peek(-1).span)
        while True:
            if cur.match("PUNCT", "."):
                fname = cur.expect("WORD").value
                lv = FieldLValue(lv, fname, span=lv.span)
            elif cur.match("PUNCT", "["):
                idx = self._parse_expr(cur)
                cur.expect("PUNCT", "]")
                lv = IndexLValue(lv, idx, span=lv.span)
            else:
                break
        return lv

    def _expr_to_lvalue(self, e: Expr) -> LValue:
        if isinstance(e, VarExpr):
            return VarLValue(e.name, span=e.span)
        if isinstance(e, FieldAccess):
            return FieldLValue(self._expr_to_lvalue(e.obj), e.field_name, span=e.span)
        if isinstance(e, IndexAccess):
            return IndexLValue(self._expr_to_lvalue(e.obj), e.index, span=e.span)
        raise ParseError("Invalid VibeLang assignment target", e.span)

    def _parse_expr(self, cur: _LineCursor) -> Expr:
        return self._parse_or(cur)

    def _parse_or(self, cur: _LineCursor) -> Expr:
        left = self._parse_and(cur)
        while cur.match("OP", "||") or cur.match_word("or"):
            right = self._parse_and(cur)
            left = BinOp(BinOpKind.OR, left, right, span=left.span)
        return left

    def _parse_and(self, cur: _LineCursor) -> Expr:
        left = self._parse_cmp(cur)
        while cur.match("OP", "&&") or cur.match_word("and"):
            right = self._parse_cmp(cur)
            left = BinOp(BinOpKind.AND, left, right, span=left.span)
        return left

    def _parse_cmp(self, cur: _LineCursor) -> Expr:
        left = self._parse_add(cur)
        while True:
            sp = cur.peek().span
            # Symbolic comparisons
            if cur.at("OP") and cur.peek().value in ("==", "!=", "<", "<=", ">", ">="):
                op = cur.advance().value
                kind = {
                    "==": BinOpKind.EQ, "!=": BinOpKind.NE,
                    "<": BinOpKind.LT, "<=": BinOpKind.LE,
                    ">": BinOpKind.GT, ">=": BinOpKind.GE,
                }[op]
                left = BinOp(kind, left, self._parse_add(cur), span=sp)
                continue
            # Natural-English comparisons
            if cur.match_word("equals"):
                left = BinOp(BinOpKind.EQ, left, self._parse_add(cur), span=sp)
                continue
            if cur.match_word("contains"):
                left = PendingContains(left, self._parse_add(cur), span=sp)
                continue
            if cur.at_word("is", "are", "does"):
                save = cur.idx
                cur.advance()
                if cur.match_word("in"):
                    left = PendingContains(self._parse_add(cur), left, span=sp)
                    continue
                if cur.match_word("not"):
                    if cur.match_word("in"):
                        left = UnaryOp(UnaryOpKind.NOT, PendingContains(self._parse_add(cur), left, span=sp), span=sp)
                        continue
                    cur.match_word("equal")
                    cur.match_word("to")
                    left = BinOp(BinOpKind.NE, left, self._parse_add(cur), span=sp)
                    continue
                if cur.match_word("equal"):
                    cur.match_word("to")
                    left = BinOp(BinOpKind.EQ, left, self._parse_add(cur), span=sp)
                    continue
                if cur.match_word("at"):
                    if cur.match_word("most"):
                        left = BinOp(BinOpKind.LE, left, self._parse_add(cur), span=sp)
                        continue
                    if cur.match_word("least"):
                        left = BinOp(BinOpKind.GE, left, self._parse_add(cur), span=sp)
                        continue
                if cur.match_word("less"):
                    cur.match_word("than")
                    if cur.match_word("or"):
                        cur.match_word("equal")
                        cur.match_word("to")
                        left = BinOp(BinOpKind.LE, left, self._parse_add(cur), span=sp)
                    else:
                        left = BinOp(BinOpKind.LT, left, self._parse_add(cur), span=sp)
                    continue
                if cur.match_word("greater", "more", "bigger"):
                    cur.match_word("than")
                    if cur.match_word("or"):
                        cur.match_word("equal")
                        cur.match_word("to")
                        left = BinOp(BinOpKind.GE, left, self._parse_add(cur), span=sp)
                    else:
                        left = BinOp(BinOpKind.GT, left, self._parse_add(cur), span=sp)
                    continue
                cur.idx = save
            if cur.at_word("in") and cur.peek(1).kind != "EOF":
                # Don't consume `in` inside `for x in ...` because `_parse_for` already handles `in`
                pass
            break
        return left

    def _parse_add(self, cur: _LineCursor) -> Expr:
        left = self._parse_mul(cur)
        while True:
            sp = cur.peek().span
            if cur.match("OP", "+") or cur.match_word("plus"):
                left = BinOp(BinOpKind.ADD, left, self._parse_mul(cur), span=sp)
            elif cur.match("OP", "-") or cur.match_word("minus"):
                left = BinOp(BinOpKind.SUB, left, self._parse_mul(cur), span=sp)
            else:
                break
        return left

    def _parse_mul(self, cur: _LineCursor) -> Expr:
        left = self._parse_unary(cur)
        while True:
            sp = cur.peek().span
            if cur.match("OP", "*") or cur.match_word("times"):
                left = BinOp(BinOpKind.MUL, left, self._parse_unary(cur), span=sp)
            elif cur.match("OP", "//"):
                left = BinOp(BinOpKind.FLOOR_DIV, left, self._parse_unary(cur), span=sp)
            elif cur.match("OP", "/"):
                left = BinOp(BinOpKind.FDIV, left, self._parse_unary(cur), span=sp)
            elif cur.match_word("integer") and cur.at_word("divided"):
                cur.advance()
                cur.match_word("by")
                left = BinOp(BinOpKind.IDIV, left, self._parse_unary(cur), span=sp)
            elif cur.match_word("divided"):
                cur.match_word("by")
                left = BinOp(BinOpKind.FDIV, left, self._parse_unary(cur), span=sp)
            elif cur.match("OP", "%") or cur.match_word("mod", "modulo"):
                left = BinOp(BinOpKind.MOD, left, self._parse_unary(cur), span=sp)
            else:
                break
        return left

    def _parse_unary(self, cur: _LineCursor) -> Expr:
        sp = cur.peek().span
        if cur.match("OP", "-"):
            op = self._parse_unary(cur)
            if isinstance(op, IntLit):
                return IntLit(-op.value, span=sp)
            if isinstance(op, FloatLit):
                return FloatLit(-op.value, span=sp)
            return UnaryOp(UnaryOpKind.NEG, op, span=sp)
        if cur.match("OP", "!") or cur.match_word("not"):
            return UnaryOp(UnaryOpKind.NOT, self._parse_unary(cur), span=sp)
        return self._parse_postfix(cur)

    def _parse_postfix(self, cur: _LineCursor) -> Expr:
        expr = self._parse_primary(cur)
        while True:
            if cur.match("PUNCT", "."):
                m = cur.expect("WORD")
                if cur.match("PUNCT", "("):
                    args = self._parse_paren_args(cur)
                    expr = self._lower_method(expr, m.value, args, m.span)
                else:
                    expr = FieldAccess(expr, m.value, span=m.span)
            elif cur.match("PUNCT", "["):
                idx = self._parse_expr(cur)
                cur.expect("PUNCT", "]")
                expr = IndexAccess(expr, idx, span=expr.span)
            else:
                break
        return expr

    def _lower_method(self, obj: Expr, m: str, args: list[Expr], sp: SourceSpan) -> Expr:
        low = m.lower()
        if low in ("append", "push") and len(args) == 1:
            return BuiltinExpr(BuiltinKind.LIST_PUSH, [obj, args[0]], span=sp)
        if low == "pop" and not args:
            return BuiltinExpr(BuiltinKind.LIST_POP, [obj], span=sp)
        if low in ("len", "length", "size") and not args:
            return PendingLen(obj, sp)
        if low == "upper" and not args:
            return BuiltinExpr(BuiltinKind.STR_UPPER, [obj], span=sp)
        if low == "lower" and not args:
            return BuiltinExpr(BuiltinKind.STR_LOWER, [obj], span=sp)
        if low == "trim" and not args:
            return BuiltinExpr(BuiltinKind.STR_TRIM, [obj], span=sp)
        if low == "split" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_SPLIT, [obj, args[0]], span=sp)
        if low == "join" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.STR_JOIN, [obj, args[0]], span=sp)
        if low == "replace" and len(args) == 2:
            return BuiltinExpr(BuiltinKind.STR_REPLACE, [obj, args[0], args[1]], span=sp)
        if low == "contains" and len(args) == 1:
            return PendingContains(obj, args[0], span=sp)
        if low == "has" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.MAP_HAS, [obj, args[0]], span=sp)
        if low == "keys" and not args:
            return BuiltinExpr(BuiltinKind.MAP_KEYS, [obj], span=sp)
        raise UnsupportedFeatureError(f"Unsupported VibeLang method '.{m}()'", sp)

    def _parse_paren_args(self, cur: _LineCursor) -> list[Expr]:
        args: list[Expr] = []
        while not cur.at("PUNCT", ")") and not cur.at_end():
            args.append(self._parse_expr(cur))
            if not cur.match("PUNCT", ","):
                break
        cur.expect("PUNCT", ")")
        return args

    def _parse_primary(self, cur: _LineCursor) -> Expr:
        t = cur.peek()
        sp = t.span
        if t.kind == "INT":
            cur.advance()
            return IntLit(int(t.value), span=sp)
        if t.kind == "FLOAT":
            cur.advance()
            return FloatLit(float(t.value), span=sp)
        if t.kind == "STR":
            cur.advance()
            return StrLit(t.value, span=sp)

        if t.kind == "WORD":
            lw = t.low
            if lw in ("true", "yes"):
                cur.advance()
                return BoolLit(True, span=sp)
            if lw in ("false", "no"):
                cur.advance()
                return BoolLit(False, span=sp)

            # Natural English phrase expressions
            if lw in ("a", "an") and cur.peek(1).low == "new":
                cur.advance()
            if cur.match_word("new"):
                sname = cur.expect("WORD").value
                fields: list[tuple[str, Expr]] = []
                if cur.match("PUNCT", "("):
                    vals = self._parse_paren_args(cur)
                    fnames = self.struct_fields.get(sname, [])
                    return StructLit(sname, list(zip(fnames, vals)), span=sp)
                if cur.match_word("with"):
                    while not cur.at_end():
                        fn = cur.expect("WORD").value
                        cur.match("OP", "=") or cur.match_word("as", "to")
                        fv = self._parse_expr(cur)
                        fields.append((fn, fv))
                        if not (cur.match("PUNCT", ",") or cur.match_word("and")):
                            break
                return StructLit(sname, fields, span=sp)

            if cur.match_word("length"):
                cur.expect_word_any("of")
                return PendingLen(self._parse_postfix(cur), sp)
            if cur.match_word("uppercase"):
                cur.expect_word_any("of")
                return BuiltinExpr(BuiltinKind.STR_UPPER, [self._parse_postfix(cur)], span=sp)
            if cur.match_word("lowercase"):
                cur.expect_word_any("of")
                return BuiltinExpr(BuiltinKind.STR_LOWER, [self._parse_postfix(cur)], span=sp)
            if cur.match_word("trim"):
                cur.expect_word_any("of")
                return BuiltinExpr(BuiltinKind.STR_TRIM, [self._parse_postfix(cur)], span=sp)
            if cur.match_word("keys"):
                cur.expect_word_any("of")
                return BuiltinExpr(BuiltinKind.MAP_KEYS, [self._parse_postfix(cur)], span=sp)
            if cur.match_word("square") and cur.peek(1).low == "root":
                cur.advance()
                cur.expect_word_any("of")
                return BuiltinExpr(BuiltinKind.SQRT, [self._parse_postfix(cur)], span=sp)
            if cur.match_word("absolute") and cur.peek(1).low == "value":
                cur.advance()
                cur.expect_word_any("of")
                return BuiltinExpr(BuiltinKind.ABS, [self._parse_postfix(cur)], span=sp)
            if cur.match_word("minimum"):
                cur.expect_word_any("of")
                a = self._parse_expr(cur)
                cur.expect_word_any("and")
                b = self._parse_expr(cur)
                return BuiltinExpr(BuiltinKind.MIN, [a, b], span=sp)
            if cur.match_word("maximum"):
                cur.expect_word_any("of")
                a = self._parse_expr(cur)
                cur.expect_word_any("and")
                b = self._parse_expr(cur)
                return BuiltinExpr(BuiltinKind.MAX, [a, b], span=sp)
            if cur.match_word("substring", "slice"):
                cur.match_word("of")
                obj = self._parse_postfix(cur)
                cur.expect_word_any("from")
                lo = self._parse_expr(cur)
                cur.expect_word_any("to")
                hi = self._parse_expr(cur)
                return PendingSlice(obj, lo, hi, span=sp)
            if cur.match_word("split"):
                s = self._parse_postfix(cur)
                cur.expect_word_any("by", "on")
                sep = self._parse_postfix(cur)
                return BuiltinExpr(BuiltinKind.STR_SPLIT, [s, sep], span=sp)
            if cur.match_word("join"):
                arr = self._parse_postfix(cur)
                cur.expect_word_any("with", "by")
                sep = self._parse_postfix(cur)
                return BuiltinExpr(BuiltinKind.STR_JOIN, [arr, sep], span=sp)
            if cur.match_word("convert"):
                val = self._parse_expr(cur)
                cur.expect_word_any("to", "as")
                ty = self._parse_type_phrase(cur)
                if ty == INT_TYPE:
                    return BuiltinExpr(BuiltinKind.TO_INT, [val], span=sp)
                if ty == FLOAT_TYPE:
                    return BuiltinExpr(BuiltinKind.TO_FLOAT, [val], span=sp)
                if ty == STR_TYPE:
                    return BuiltinExpr(BuiltinKind.TO_STR, [val], span=sp)
                raise UnsupportedFeatureError(f"Cannot convert to {ty}", sp)

            ident = cur.advance().value
            # Function or struct call `foo(a, b)`
            if cur.match("PUNCT", "("):
                args = self._parse_paren_args(cur)
                return self._lower_call(ident, args, sp)
            # Natural call: `call foo with a, b` -> handled if `ident == "call"`? Let's support `call foo with a, b` too!
            if lw == "call" and cur.peek().kind == "WORD":
                fname = cur.advance().value
                args = []
                if cur.match_word("with"):
                    while not cur.at_end():
                        args.append(self._parse_expr(cur))
                        if not (cur.match("PUNCT", ",") or cur.match_word("and")):
                            break
                return self._lower_call(fname, args, sp)
            return VarExpr(ident, span=sp)

        if cur.match("PUNCT", "["):
            elems: list[Expr] = []
            while not cur.at("PUNCT", "]") and not cur.at_end():
                elems.append(self._parse_expr(cur))
                if not cur.match("PUNCT", ","):
                    break
            cur.expect("PUNCT", "]")
            return ListLit(elems, span=sp)

        if cur.match("PUNCT", "{"):
            entries: list[tuple[Expr, Expr]] = []
            while not cur.at("PUNCT", "}") and not cur.at_end():
                ke = self._parse_expr(cur)
                cur.expect("PUNCT", ":")
                ve = self._parse_expr(cur)
                entries.append((ke, ve))
                if not cur.match("PUNCT", ","):
                    break
            cur.expect("PUNCT", "}")
            return MapLit(entries, span=sp)

        if cur.match("PUNCT", "("):
            e = self._parse_expr(cur)
            cur.expect("PUNCT", ")")
            return e

        raise ParseError(f"Unexpected token {t.kind}({t.value!r}) in VibeLang expression", sp)

    def _lower_call(self, name: str, args: list[Expr], sp: SourceSpan) -> Expr:
        if name in self.struct_names:
            fnames = self.struct_fields.get(name, [])
            if len(args) != len(fnames):
                raise ParseError(f"Struct '{name}' expects {len(fnames)} fields, got {len(args)}", sp)
            return StructLit(name, list(zip(fnames, args)), span=sp)
        low = name.lower()
        if low in ("len", "length") and len(args) == 1:
            return PendingLen(args[0], sp)
        if low == "abs" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.ABS, args, span=sp)
        if low == "min" and len(args) == 2:
            return BuiltinExpr(BuiltinKind.MIN, args, span=sp)
        if low == "max" and len(args) == 2:
            return BuiltinExpr(BuiltinKind.MAX, args, span=sp)
        if low == "sqrt" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.SQRT, args, span=sp)
        if low == "floor" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.FLOOR, args, span=sp)
        if low == "ceil" and len(args) == 1:
            return BuiltinExpr(BuiltinKind.CEIL, args, span=sp)
        if low in ("int", "to_int") and len(args) == 1:
            return BuiltinExpr(BuiltinKind.TO_INT, args, span=sp)
        if low in ("float", "to_float") and len(args) == 1:
            return BuiltinExpr(BuiltinKind.TO_FLOAT, args, span=sp)
        if low in ("str", "to_str") and len(args) == 1:
            return BuiltinExpr(BuiltinKind.TO_STR, args, span=sp)
        if low == "get_or" and len(args) == 3:
            return BuiltinExpr(BuiltinKind.MAP_GET_OR, args, span=sp)
        return CallExpr(name, args, span=sp)


class _PendingAddToStmt(Stmt):
    def __init__(self, target: LValue, value: Expr, span: SourceSpan) -> None:
        super().__init__(span=span)
        self.target = target
        self.value = value


def _resolve_pending_add_to(prog: Program) -> Program:
    """Resolve `add X to Y`: if Y is a list, lower to LIST_PUSH; else AugAssign ADD."""
    struct_fields = {s.name: {f.name: f.ty for f in s.fields} for s in prog.structs}

    def infer_lv(lv: LValue, env: dict[str, IRType]) -> IRType | None:
        if isinstance(lv, VarLValue):
            return env.get(lv.name)
        if isinstance(lv, FieldLValue):
            ot = infer_lv(lv.target, env)
            if isinstance(ot, StructType):
                return struct_fields.get(ot.name, {}).get(lv.field_name)
        if isinstance(lv, IndexLValue):
            ot = infer_lv(lv.target, env)
            if isinstance(ot, ListType):
                return ot.elem
            if isinstance(ot, MapType):
                return ot.val
        return None

    def lv_to_expr(lv: LValue) -> Expr:
        if isinstance(lv, VarLValue):
            return VarExpr(lv.name, span=lv.span)
        if isinstance(lv, FieldLValue):
            return FieldAccess(lv_to_expr(lv.target), lv.field_name, span=lv.span)
        if isinstance(lv, IndexLValue):
            return IndexAccess(lv_to_expr(lv.target), lv.index, span=lv.span)
        raise AssertionError(lv)

    def walk(stmts: list[Stmt], env: dict[str, IRType]) -> list[Stmt]:
        out: list[Stmt] = []
        for st in stmts:
            if isinstance(st, VarDecl):
                if st.ty is not None:
                    env[st.name] = st.ty
                elif isinstance(st.init, IntLit):
                    env[st.name] = INT_TYPE
                elif isinstance(st.init, FloatLit):
                    env[st.name] = FLOAT_TYPE
                elif isinstance(st.init, ListLit):
                    env[st.name] = ListType(st.init.explicit_elem_type or INT_TYPE)
                out.append(st)
            elif isinstance(st, _PendingAddToStmt):
                tty = infer_lv(st.target, env)
                if isinstance(tty, ListType):
                    out.append(ExprStmt(BuiltinExpr(BuiltinKind.LIST_PUSH, [lv_to_expr(st.target), st.value], span=st.span), span=st.span))
                else:
                    out.append(AugAssignStmt(st.target, BinOpKind.ADD, st.value, span=st.span))
            elif isinstance(st, IfStmt):
                st.then_body = walk(st.then_body, dict(env))
                st.else_body = walk(st.else_body, dict(env))
                out.append(st)
            elif isinstance(st, (WhileStmt, ForRangeStmt, ForEachStmt)):
                st.body = walk(st.body, dict(env))
                out.append(st)
            else:
                out.append(st)
        return out

    for fn in prog.functions:
        env = {p.name: p.ty for p in fn.params}
        fn.body = walk(fn.body, env)
    return prog


def parse_vibe(source: str, filename: str = "<vibe>") -> Program:
    prog = VibeFrontend(source, filename).parse()
    prog = _resolve_pending_add_to(prog)
    return resolve_poly_builtins(prog)
