"""受限沙箱执行 LLM 生成的 Pandas 代码。

实现方式：不在服务进程内动态执行任何外部代码，而是把"沙箱前言 +
模型代码 + 结果序列化后记"写成临时脚本，以一次性子进程
（python -I 隔离模式）运行；数据集 JSON 通过 stdin 传入子进程，
父进程只读结构化输出，超时强杀，临时目录整体删除。
不使用 pickle，不对未受信数据做反序列化。

沙箱约束（P0 best-effort，非对抗级隔离，README 中如实说明）：
- 导入白名单：pandas/numpy/math/statistics/datetime/json/re/itertools/
  functools/collections/matplotlib/seaborn；open/exec/eval 替换为"仅限
  库内部使用"的帧检查存根（open 另限制在 MPLCONFIGDIR 缓存目录内），
  用户代码直接调用一律拒绝；
- 模型代码运行在独立、用完即毁的进程，带超时强杀；
- matplotlib/seaborn 强制 Agg 后端，子进程结束时自动把打开的 figure
  捕获为 PNG（经 charts.put_chart 入库，返回 chart_id 而非 base64）；
- 代码输出必须赋值给 result（DataFrame / Series / 标量 / 列表 / 字典），
  或至少生成一张图表。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from backend.charts import put_chart

EXEC_TIMEOUT_SECONDS = 15
MAX_TABLE_ROWS = 100
MAX_CHARTS = 6
_RESULT_SENTINEL = "===CHATBI_RESULT==="

_SANDBOX_PREAMBLE = '''
import builtins as _builtins, json as _json, sys as _sys
import base64 as _base64, io as _io, os as _os

# matplotlib 字体/配置缓存重定向到沙箱临时目录（__CACHE_DIR__ 由父进程替换为字面量），
# 进程结束随临时目录一起销毁，不污染用户缓存。
_os.makedirs(__CACHE_DIR__, exist_ok=True)
_os.environ["MPLCONFIGDIR"] = __CACHE_DIR__

# 先全量导入白名单模块（连带其 stdlib 依赖进 sys.modules 缓存），再装守卫。
import pandas as pd
import numpy as np
import math, statistics, datetime, json, re, itertools, functools, collections

# 绘图后端强制 Agg（子进程无 GUI，plt.show() 不会弹窗也不会阻塞），
# 并配置中文字体，图表在子进程结束时自动捕获为 PNG。
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 数据集经 stdin 以 JSON 传入（无 pickle、无路径拼接）；dtypes 与 columns 按位置对齐，
# 用于还原 JSON 承载不了的 dtype（日期/时间差/类别/可空类型），否则模型代码里的
# .dt / .cat 访问器会直接报错。
_TABLES = _json.load(_sys.stdin)

def _restore_dtype(series, dtype):
    if dtype.startswith("datetime64"):
        return pd.to_datetime(series)
    if dtype.startswith("timedelta64"):
        return pd.to_timedelta(series)
    if dtype == "category":
        return series.astype("category")
    if dtype in ("Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32",
                 "UInt64", "Float32", "Float64", "boolean", "string"):
        return series.astype(dtype)
    return series

def _build_tables(_tables):
    _out = {}
    for _name, _t in _tables.items():
        _frame = pd.DataFrame(_t["data"], columns=_t["columns"])
        for _i, _dt in enumerate(_t.get("dtypes") or []):
            try:
                _frame.isetitem(_i, _restore_dtype(_frame.iloc[:, _i], _dt))
            except Exception:
                pass  # 还原失败就保留推断出的 dtype，不影响其余列
        _out[_name] = _frame
    return _out

globals().update(_build_tables(_TABLES))
del _TABLES, _restore_dtype, _build_tables
for _name in ("input", "exit", "quit", "breakpoint", "help"):
    try:
        delattr(_builtins, _name)
    except AttributeError:
        pass

# open：matplotlib 运行需要读安装目录的 .mplstyle 字体样式文件、写缓存目录的
# 字体缓存。替换为受限存根：写仅限沙箱缓存目录，读额外允许库数据目录；
# 用户代码直接调用一律拒绝（发起帧带用户标记）。

def _make_open(_real_open, _sysmod, _osmod, _cache_dir, _read_roots, _marker):
    _cache = _osmod.path.realpath(_cache_dir)
    _roots = tuple(_osmod.path.realpath(p) for p in _read_roots)

    def _within_root(target, root):
        try:
            return _osmod.path.commonpath([root, target]) == root
        except ValueError:
            return False

    def _open_stub(file, mode="r", *args, **kwargs):
        try:
            caller = _sysmod._getframe(1).f_globals
        except Exception:
            caller = {}
        if caller.get(_marker):
            raise NameError("name 'open' is not defined")
        try:
            path = _osmod.fspath(file)
        except TypeError:
            return _real_open(file, mode, *args, **kwargs)
        if isinstance(path, (str, bytes)):
            if isinstance(path, bytes):
                path = path.decode("utf-8", "replace")
            real = _osmod.path.realpath(_osmod.path.abspath(path))
            if any(c in mode for c in "wax+"):
                if not _within_root(real, _cache):
                    raise PermissionError("沙箱仅允许写入缓存目录。")
            elif not any(_within_root(real, root) for root in _roots):
                raise PermissionError("沙箱禁止读取白名单目录以外的文件。")
        return _real_open(file, mode, *args, **kwargs)
    return _open_stub

_builtins.open = _make_open(_builtins.open, _sys, _os,
                            __CACHE_DIR__, __READ_ROOTS__, "__chatbi_user_marker__")

# exec/eval：解释器 import 机制（exec_module）与库内部（collections.namedtuple、
# typing 等）在运行期需要它们。替换为"仅限库内部使用"的存根——发起帧带用户
# 标记的一律拒绝；闭包工厂注入引用，避免 _real_* 名字残留到用户命名空间。

def _make_dynamic(_real_fn, _sysmod, _marker, _label):
    def _stub(*args, **kwargs):
        try:
            caller = _sysmod._getframe(1).f_globals
        except Exception:
            caller = {}
        if caller.get(_marker):
            raise NameError("name '" + _label + "' is not defined")
        return _real_fn(*args, **kwargs)
    return _stub

_builtins.exec = _make_dynamic(_builtins.exec, _sys, "__chatbi_user_marker__", "exec")
_builtins.eval = _make_dynamic(_builtins.eval, _sys, "__chatbi_user_marker__", "eval")
del _make_dynamic

# 导入守卫：仅拦截"发起帧属于用户脚本"的 import（白名单校验）；
# pandas/numpy 运行期的内部导入（如 warnings）不受影响。
# 通过闭包工厂注入引用，避免 _sys 等辅助名残留在用户命名空间。
__chatbi_user_marker__ = True

def _make_guard(_sysmod, _real, _allowed, _marker):
    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        try:
            caller = _sysmod._getframe(1).f_globals
        except Exception:
            caller = {}
        if caller.get(_marker) and (level or name.split(".")[0] not in _allowed):
            raise ImportError("沙箱禁止导入模块：" + repr(name) +
                              "（允许：" + ", ".join(sorted(_allowed)) + "）")
        return _real(name, globals, locals, fromlist, level)
    return _guarded_import

_builtins.__import__ = _make_guard(
    _sys, _builtins.__import__,
    {"pandas", "numpy", "math", "statistics", "datetime", "json",
     "re", "itertools", "functools", "collections", "matplotlib", "seaborn"},
    "__chatbi_user_marker__")

# 图表收集器：闭包持有 sys/io/base64 引用，随后从用户命名空间删除这些别名
def _make_chart_collector(_sysmod, _iomod, _b64mod, _max):
    def _collect_charts():
        charts = []
        pyplot = _sysmod.modules.get("matplotlib.pyplot")
        if pyplot is None:
            return charts
        for num in pyplot.get_fignums()[:_max]:
            try:
                buf = _iomod.BytesIO()
                pyplot.figure(num).savefig(buf, format="png", dpi=110, bbox_inches="tight")
                charts.append({"index": num,
                               "b64": _b64mod.b64encode(buf.getvalue()).decode("ascii")})
            except Exception:
                pass
        pyplot.close("all")
        return charts
    return _collect_charts

_collect_charts = _make_chart_collector(_sys, _io, _base64, %(max_charts)d)
del _make_guard, _make_chart_collector, _make_open
del _builtins, _sys, _io, _base64, _os

def _json_cell(v):
    import datetime as _dt
    if v is None or v is pd.NaT or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        f = float(v)
        return None if (f != f or f in (float("inf"), float("-inf"))) else f
    if isinstance(v, (pd.Timestamp, _dt.datetime, _dt.date, _dt.time)):
        return str(v)
    if isinstance(v, np.ndarray):
        return [_json_cell(i) for i in v.tolist()]
    if isinstance(v, (int, float, str, bool, list, dict)):
        return v
    return str(v)

def _frame_to_table(frame, columns=None):
    total = int(frame.shape[0])
    view = frame.head(%(max_rows)d)
    cols = [str(c) for c in (columns if columns is not None else view.columns)]
    rows = [[_json_cell(x) for x in row]
            for row in view.itertuples(index=False, name=None)]
    return {"columns": cols, "rows": rows, "total_rows": total,
            "truncated": total > %(max_rows)d}

def _serialize(result):
    if isinstance(result, pd.DataFrame):
        return {"kind": "table", "table": _frame_to_table(result)}
    if isinstance(result, pd.Series):
        frame = result.to_frame(name=str(result.name) if result.name is not None else "value")
        frame = frame.reset_index()
        return {"kind": "table", "table": _frame_to_table(frame)}
    if isinstance(result, dict):
        items = list(result.items())
        rows = [[_json_cell(k), _json_cell(v)] for k, v in items[:%(max_rows)d]]
        return {"kind": "table", "table": {"columns": ["key", "value"], "rows": rows,
                "total_rows": len(items), "truncated": len(items) > %(max_rows)d}}
    if isinstance(result, (list, tuple)):
        items = list(result)
        if items and all(isinstance(i, dict) for i in items):
            return {"kind": "table", "table": _frame_to_table(pd.DataFrame(items))}
        rows = [[_json_cell(i)] for i in items[:%(max_rows)d]]
        return {"kind": "table", "table": {"columns": ["value"], "rows": rows,
                "total_rows": len(items), "truncated": len(items) > %(max_rows)d}}
    return {"kind": "value", "value": _json_cell(result)}
''' % {"max_rows": MAX_TABLE_ROWS, "max_charts": MAX_CHARTS}

_SANDBOX_EPILOGUE = '''
_r = globals().get("result")
_charts = _collect_charts()
if _r is None and not _charts:
    _payload = {"ok": False, "error": "代码没有给 result 赋值，也没有生成图表（用 plt 绘图后会被自动捕获，无需 savefig/show）。"}
else:
    _payload = {"ok": True}
    if _r is not None:
        _payload.update(_serialize(_r))
    else:
        _payload["kind"] = "none"
    if _charts:
        _payload["charts"] = _charts
print(%(sentinel)r)
print(_json.dumps(_payload, ensure_ascii=True, default=str))
''' % {"sentinel": _RESULT_SENTINEL}


def _script_path_in(base_dir: str) -> Path:
    """在基目录内生成固定脚本路径：禁止相对片段与 ..，realpath 后必须仍在基目录内。"""
    filename = "run_script.py"
    base = os.path.realpath(base_dir)
    target = os.path.realpath(os.path.join(base, filename))
    if os.path.commonpath([base, target]) != base:
        raise ValueError("路径超出允许的临时目录范围")
    return Path(target)


def _json_serializable(df):
    """to_json 无法序列化的列（如 period）降级为字符串列，避免整轮对话直接失败。"""
    try:
        df.to_json(orient="split", date_format="iso")
        return df
    except Exception:
        pass
    out = df.copy()
    for i in range(out.shape[1]):
        try:
            out.iloc[:, [i]].to_json(orient="split", date_format="iso")
        except Exception:
            out.isetitem(i, out.iloc[:, i].astype(str))
    return out


def dump_frame(df) -> str:
    """单个 DataFrame -> {"columns": [...], "data": [[...]], "dtypes": [...]} 的 JSON 字符串。

    dtypes 与 columns 按位置对齐，供子进程还原 JSON 无法承载的 dtype（日期/类别/可空类型）。
    """
    safe = _json_serializable(df)
    split = json.loads(safe.to_json(orient="split", date_format="iso"))
    return json.dumps({
        "columns": [str(c) for c in split["columns"]],
        "data": split["data"],
        "dtypes": [str(safe.iloc[:, i].dtype) for i in range(safe.shape[1])],
    }, ensure_ascii=True)


def dumps_tables(datasets: dict[str, object]) -> str:
    """{变量名: DataFrame} -> 子进程 stdin 需要的整段 JSON。"""
    return "{" + ", ".join(f"{json.dumps(name)}: {dump_frame(df)}"
                           for name, df in datasets.items()) + "}"


_MPL_DATA_PATH: str | None = None
_MPL_CACHE_DIR = Path(__file__).resolve().parent / "data" / "mplcache"


def _mpl_data_path() -> str:
    """matplotlib 安装数据目录（.mplstyle 等只读资源），供 open 存根白名单。"""
    global _MPL_DATA_PATH
    if _MPL_DATA_PATH is None:
        import matplotlib

        _MPL_DATA_PATH = matplotlib.get_data_path()
    return _MPL_DATA_PATH


def _mpl_cache_dir() -> str:
    """matplotlib 字体缓存目录，跨执行复用。

    每次执行都新建缓存目录时，matplotlib 要重建字体索引（实测每轮多花约 0.6s）。
    放在项目 data 目录下而不是系统临时目录，避免临时目录被他人预占。
    """
    _MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return str(_MPL_CACHE_DIR.resolve())


def run_in_sandbox(code: str, datasets: dict[str, object],
                   payload: str | None = None) -> dict:
    """在一次性子进程中运行代码。

    datasets: {变量名: DataFrame}，变量名注入子脚本全局命名空间。
    payload: dumps_tables 产出的整段 JSON，传入时跳过重复序列化（同一数据集多轮复用）。
    返回 {ok, kind?, table?/value?, stdout, error?}。
    """
    tmp = tempfile.mkdtemp(prefix="chatbi-sandbox-")
    try:
        script_path = _script_path_in(tmp)
        cache_dir = _mpl_cache_dir()
        preamble = (_SANDBOX_PREAMBLE
                    .replace("__CACHE_DIR__", json.dumps(cache_dir))
                    .replace("__READ_ROOTS__", json.dumps([cache_dir, _mpl_data_path()])))
        script = (preamble
                  + "\n\n# ---- LLM generated code ----\n" + code
                  + "\n\n# ---- epilogue ----\n" + _SANDBOX_EPILOGUE)
        script_path.write_text(script, encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            # -X utf8 而非依赖 PYTHONIOENCODING：-I 隐含 -E，会忽略环境变量
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", "-I", str(script_path)],
                input=payload if payload is not None else dumps_tables(datasets),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=EXEC_TIMEOUT_SECONDS,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "",
                    "error": f"执行超时（>{EXEC_TIMEOUT_SECONDS}s），进程已终止。请简化计算逻辑。"}
        except OSError as exc:
            return {"ok": False, "stdout": "", "error": f"无法启动执行子进程：{exc}"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    if _RESULT_SENTINEL in stdout:
        user_stdout, _, result_part = stdout.partition(_RESULT_SENTINEL)
        lines = [line for line in result_part.splitlines() if line.strip()]
        try:
            payload = json.loads(lines[0]) if lines else {"ok": False, "error": "沙箱输出为空。"}
        except json.JSONDecodeError:
            payload = {"ok": False, "error": "沙箱输出解析失败。"}
        payload["stdout"] = (payload.get("stdout") or "") + user_stdout
        raw_charts = payload.pop("charts", None)
        if isinstance(raw_charts, list):
            saved = []
            for i, item in enumerate(raw_charts):
                if isinstance(item, dict) and item.get("b64"):
                    chart = put_chart(item["b64"], item.get("index", i + 1))
                    if chart:
                        saved.append(chart)
            if saved:
                payload["charts"] = saved
        return payload
    if stderr.strip():
        # 未跑到后记：语法错误 / 沙箱拦截 / 未捕获异常
        tail = "\n".join(stderr.strip().splitlines()[-25:])
        return {"ok": False, "stdout": stdout, "error": tail}
    return {"ok": False, "stdout": stdout,
            "error": f"子进程异常退出（exit={proc.returncode}），可能超出内存限制。"}
