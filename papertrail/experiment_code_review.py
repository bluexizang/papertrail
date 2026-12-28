"""用受限 Python AST 将论文中的移除声明和损失符号对照到静态训练路径。"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

_HELP = (
    "/experiment code demo\n"
    "/experiment code 仓库目录 论文.md 训练.py 配置.json 入口函数 [开关名]\n"
    "三个文件使用仓库内相对路径。论文独立两行写“移除 adapter”与 "
    "“loss = main + alpha * aux”。默认开关 use_adapter。\n"
    "假定入口形参 cfg 或 config 为所选 JSON。只读静态核对，不导入或执行训练文件。"
)
_DEMO = (
    "消融实验移除 adapter。\n$loss = main + alpha * aux$\n",
    "def step():\n    adapter()\n\ndef train(cfg, main, alpha, aux):\n"
    "    if cfg['use_adapter']:\n        adapter()\n"
    "    step()\n    loss = main - alpha * aux\n    return loss\n\n"
    "def adapter():\n    pass\n",
    '{\n  "use_adapter": false\n}',
)
_NAME = r"[A-Za-z_][A-Za-z_0-9]*"
_REMOVAL = re.compile(
    rf"^(?:消融实验)?(?:移除|禁用|去掉|remove|disable)\s*[｢\x60]?({_NAME})[\x60｣]?[。.]?$",
    re.I,
)
_FORMULA = re.compile(r"(?:loss|L)\s*=\s*(.+)$")
_LIMIT = 512 * 1024


def _read(root: Path, name: str, extensions: set[str]) -> str:
    """只读限定大小的仓库内普通文件，拒绝路径逃逸。"""
    path = Path(name)
    if path.anchor or ".." in path.parts or ":" in name or path.is_reserved():
        raise ValueError("请使用仓库内相对路径。")
    target = (root / path).resolve(strict=True)
    if (
        not target.is_relative_to(root)
        or not target.is_file()
        or target.suffix.lower() not in extensions
    ):
        raise ValueError("文件类型不符或路径不在指定仓库内。")
    with target.open("rb") as stream:
        data = stream.read(_LIMIT + 1)
    if len(data) > _LIMIT or b"\0" in data:
        raise ValueError("只支持不超过 512 KiB 的 UTF-8 文本。")
    return data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def _config(raw: str, key: str) -> tuple[bool | None, int | None]:
    """从顶层对象按实际键位置读取布尔值，重复键拒绝采用。"""
    decoder = json.JSONDecoder()
    if not isinstance(json.loads(raw), dict):
        raise ValueError("配置须为 JSON 对象。")
    i = raw.index("{") + 1
    found = {}
    while True:
        while raw[i].isspace() or raw[i] == ",":
            i += 1
        if raw[i] == "}":
            break
        start = i
        name, i = decoder.raw_decode(raw, i)
        if name in found:
            raise ValueError("配置顶层有重复键。")
        i = raw.index(":", i) + 1
        while raw[i].isspace():
            i += 1
        value, i = decoder.raw_decode(raw, i)
        line = raw.count("\n", 0, start) + 1 if name == key else None
        found[name] = (value if isinstance(value, bool) else None, line)
    return found.get(key, (None, None))


def _shape(expr: ast.expr) -> tuple[str, str, str] | None:
    r"""仅比较同一加减节点两侧乘积的语法树，如 \(L=a\pm b c\)。"""
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, (ast.Add, ast.Sub)):
        return None
    if sum(1 for _ in ast.walk(expr)) > 128:
        return None
    for term in (expr.left, expr.right):
        if any(
            not isinstance(node, (ast.Name, ast.Load, ast.BinOp, ast.Mult))
            for node in ast.walk(term)
        ):
            return None
    return (
        ast.dump(expr.left),
        "+" if isinstance(expr.op, ast.Add) else "-",
        ast.dump(expr.right),
    )


def _claims(text: str) -> tuple[int, str, int, str]:
    """只接受唯一明确的移除声明与独立公式行，保留原始行号。"""
    modules = []
    formulas = []
    for line, raw in enumerate(text.splitlines(), 1):
        value = raw.strip().strip("$").strip()
        if m := _REMOVAL.fullmatch(value):
            modules.append((line, m[1]))
        if m := _FORMULA.fullmatch(value):
            formulas.append((line, m[1]))
    if len(modules) != 1 or len(formulas) != 1:
        raise ValueError("未识别唯一的移除声明和损失公式，无法确定核对对象。\n" + _HELP)
    return *modules[0], *formulas[0]


@dataclass
class _Trace:
    """仅记录从指定入口可静态确定的路径，遇到动态语义停止猜测。"""

    component: str
    flag: str
    enabled: bool | None
    functions: dict[str, ast.FunctionDef]
    absent: bool = False
    path: list[str] = field(default_factory=list)
    calls: list[int] = field(default_factory=list)
    excluded: list[int] = field(default_factory=list)
    loss: ast.Assign | None = None
    sink: int | None = None
    unknown: str = ""
    visits: int = 0

    def condition(self, node: ast.expr, config: set[str]) -> bool | None:
        """只求值字面布尔、指定配置下标和逻辑非。"""
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            if isinstance(node.operand, ast.UnaryOp):
                return None
            result = self.condition(node.operand, config)
            return not result if result is not None else None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in config
            and not node.keywords
            and len(node.args) in (1, 2)
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == self.flag
        ):
            if len(node.args) == 2:
                default = node.args[1]
                if not isinstance(default, ast.Constant) or not isinstance(
                    default.value, bool
                ):
                    return None
                if self.absent:
                    self.path.append(f"行 {node.lineno} 使用默认值 {default.value}")
                    return default.value
            return self.enabled
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in config
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == self.flag
        ):
            return self.enabled
        return None

    def walk(self, name: str, config: set[str], stack: tuple[str, ...] = ()) -> None:
        """按顺序跟踪同文件直接调用、已确定分支、返回值和反传。"""
        fn = self.functions.get(name)
        if not fn or fn.decorator_list or name in stack or len(stack) >= 12:
            self.unknown = f"函数 {name} 无法唯一展开"
            return
        self.path.append(f"{name} 行 {fn.lineno}")
        names = {self.component, *self.functions}
        for item in ast.walk(fn):
            if (isinstance(item, ast.arg) and item.arg in names) or (
                isinstance(item, ast.Name)
                and isinstance(item.ctx, ast.Store)
                and item.id in names
            ):
                self.unknown = f"行 {item.lineno} 函数或组件名称被遮蔽"
                return
        if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(fn)):
            self.unknown = "生成器调用"
            return
        todo = list(reversed(fn.body))
        current = None
        while todo and not self.unknown:
            self.visits += 1
            node = todo.pop()
            line = node.lineno
            if self.visits > 128:
                self.unknown = "路径超过 128 步"
                return
            if isinstance(node, ast.If):
                active = self.condition(node.test, config)
                if active is None:
                    self.unknown = f"行 {line} 分支条件动态或配置值缺失"
                    return
                self.path.append(f"行 {line} 条件 {active}")
                chosen, skipped = (
                    (node.body, node.orelse) if active else (node.orelse, node.body)
                )
                for stmt in skipped:
                    for call in ast.walk(stmt):
                        if (
                            isinstance(call, ast.Call)
                            and isinstance(call.func, ast.Name)
                            and call.func.id == self.component
                        ):
                            self.excluded.append(call.lineno)
                todo.extend(reversed(chosen))
                continue
            if isinstance(node, ast.Pass):
                continue
            if not isinstance(node, (ast.Assign, ast.Expr, ast.Return)):
                self.unknown = f"行 {line} {type(node).__name__} 未展开"
                return
            value = node.value
            if isinstance(node, ast.Assign):
                if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                    self.unknown = f"行 {line} 间接写入"
                    return
                target = node.targets[0].id
                if (
                    target in config
                    or target == self.component
                    or target in self.functions
                ):
                    self.unknown = f"行 {line} 绑定发生变化"
                    return
                if target == "loss":
                    current = node
            if isinstance(value, ast.Call):
                func = value.func
                if any(
                    isinstance(n, ast.Call) and n is not value for n in ast.walk(value)
                ):
                    self.unknown = f"行 {line} 嵌套调用"
                    return
                if isinstance(func, ast.Name) and func.id == self.component:
                    self.calls.append(line)
                    self.path.append(f"{self.component} 行 {line}")
                elif isinstance(func, ast.Name) and func.id in self.functions:
                    helper = self.functions[func.id]
                    args = helper.args
                    if (
                        value.keywords
                        or args.vararg
                        or args.kwarg
                        or args.kwonlyargs
                        or args.posonlyargs
                        or len(args.args) != len(value.args)
                    ):
                        self.unknown = f"行 {line} 实参与形参未对齐"
                        return
                    mapped = {
                        param.arg
                        for param, arg in zip(args.args, value.args)
                        if isinstance(arg, ast.Name) and arg.id in config
                    }
                    self.path.append(f"行 {line} 调用")
                    self.walk(func.id, mapped, (*stack, name))
                elif (
                    isinstance(func, ast.Attribute)
                    and func.attr == "backward"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "loss"
                ):
                    if self.sink is not None:
                        self.unknown = f"行 {line} 多次反传"
                        return
                    self.loss, self.sink = current, line
                else:
                    self.unknown = f"行 {line} 动态或外部调用"
                    return
            elif value is not None and any(
                isinstance(
                    n,
                    (
                        ast.Call,
                        ast.IfExp,
                        ast.Lambda,
                        ast.NamedExpr,
                        ast.BoolOp,
                        ast.Subscript,
                        ast.Attribute,
                    ),
                )
                for n in ast.walk(value)
            ):
                self.unknown = f"行 {line} 动态表达式"
                return
            if isinstance(node, ast.Return):
                if (
                    not stack
                    and self.sink is None
                    and isinstance(value, ast.Name)
                    and value.id == "loss"
                ):
                    self.loss, self.sink = current, line
                return


def code_review(args: list[str]) -> str:
    """只读检查指定仓库内的论文、Python 源码和 JSON 配置。

    Parameters
    ----------
    args : list[str]
        入口 code 后的参数，或 demo 使用内置合成反例。

    Returns
    -------
    str
        带原文行号、静态执行路径和未决原因的终端报告。
    """
    if not args:
        return _HELP
    try:
        if args == ["demo"]:
            names = ["paper.md", "train.py", "config.json"]
            paper, source, raw = _DEMO
            entry = "train"
        elif len(args) in (5, 6):
            root = Path(args[0]).resolve(strict=True)
            if not root.is_dir():
                raise ValueError("仓库根目录无效。")
            names = args[1:4]
            entry = args[4]
            paper = _read(root, names[0], {".md", ".tex", ".txt"})
            source = _read(root, names[1], {".py"})
            raw = _read(root, names[2], {".json"})
        else:
            raise ValueError(_HELP)
        removal, component, formula, expression = _claims(paper)
        key = args[5] if len(args) == 6 else "use_" + component
        if not all(re.fullmatch(_NAME, n) for n in (entry, key)):
            raise ValueError("入口函数和开关名须为简单标识符。")
        enabled, config_line = _config(raw, key)
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 30000:
            raise ValueError("训练文件超过 30000 个语法节点。")
        normalized = (
            expression.replace(r"\cdot", "*")
            .replace(r"\alpha", "alpha")
            .replace("−", "-")
        )
        try:
            expected = _shape(ast.parse(normalized, mode="eval").body)
        except SyntaxError:
            expected = None
    except (
        OSError,
        RuntimeError,
        SyntaxError,
        json.JSONDecodeError,
        UnicodeError,
    ) as exc:
        raise ValueError(f"无法安全解析指定文件 · {type(exc).__name__}") from None

    functions: dict[str, ast.FunctionDef] = {}
    trace = _Trace(component, key, enabled, functions, absent=config_line is None)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in functions:
            functions[node.name] = node
        elif isinstance(node, (ast.Import, ast.ImportFrom)) or (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        ):
            continue
        else:
            trace.unknown = f"行 {node.lineno} 顶层语句或重复定义"
            break
    if not trace.unknown and entry in functions:
        params = {arg.arg for arg in functions[entry].args.args}
        trace.walk(entry, params & {"cfg", "config"})
    elif not trace.unknown:
        trace.unknown = "入口不存在或不是同步函数"
    location = f"{names[2]}:{config_line or '?'}"
    lines = [
        ("合成示例 · " if args == ["demo"] else "") + "论文与代码静态核对 · 未运行代码",
        f"{names[0]}:{removal} · {paper.splitlines()[removal - 1].strip()[:180]}",
        f"{names[0]}:{formula} · {paper.splitlines()[formula - 1].strip()[:180]}",
        f"{location} · {key} = {enabled if enabled is not None else '未知'}",
        f"{names[1]} · 静态路径 · " + (" → ".join(trace.path) or "未知"),
    ]
    if trace.calls:
        lines.append(f"移除声明冲突 · {names[1]}:{trace.calls[0]} 直接调用 {component}")
        if trace.excluded:
            lines.append(f"另有调用已被条件排除 · {names[1]}:{trace.excluded[0]}")
    elif trace.excluded and not trace.unknown:
        lines.append(f"关闭分支已排除 · {names[1]}:{trace.excluded[0]} 此处调用不可达")
    else:
        lines.append("移除声明未知 · 未确认指定组件的直接调用")
    loss = trace.loss
    actual = _shape(loss.value) if loss else None
    if (
        loss
        and actual
        and expected
        and actual[::2] == expected[::2]
        and not trace.unknown
    ):
        status = "公式同形同号" if actual[1] == expected[1] else "公式符号冲突"
        lines.append(
            f"{status} · 论文 {expected[1]} / 源码 {actual[1]} · "
            f"{names[1]}:{loss.lineno} → 使用行 {trace.sink} · "
            f"{ast.unparse(loss)[:180]}"
        )
    else:
        lines.append("公式未知 · 仅核对同形加减式及明确返回或反传的 loss")
    if trace.unknown:
        lines.append("未决 · " + trace.unknown)
    lines.append(
        "假定入口 cfg/config 使用指定配置。仅核对直接调用和表达式写法，"
        "不证明运行结果或数学等价。"
    )
    return "\n".join(
        "".join(ch if ch.isprintable() else " " for ch in line) for line in lines
    )
