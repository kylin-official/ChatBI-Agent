"""受限沙箱执行 LLM 生成的 Pandas 代码。

实现方式：不在服务进程内动态执行任何外部代码，而是把"沙箱前言 +
模型代码 + 结果序列化后记"写成临时脚本，以一次性子进程
（python -I 隔离模式）运行；数据集 JSON 通过 stdin 传入子进程，
父进程只读结构化输出，超时强杀，临时目录整体删除。
不使用 pickle，不对未受信数据做反序列化。

沙箱约束（best-effort 进程级隔离，非对抗级微虚机隔离，README 中如实说明）：
- 导入白名单：pandas/numpy/duckdb（只读受限代理）/math/statistics/datetime/json/re/
  itertools/functools/collections/matplotlib/seaborn；open/exec/eval 替换为"仅限
  库内部使用"的帧检查存根（open 另限制在 MPLCONFIGDIR 缓存目录内），
  用户代码直接调用一律拒绝；
- DuckDB 安全锁死：仅注册当前会话 Parquet 只读视图，设置 allowed_paths +
  enable_external_access=false + lock_configuration=true，并在 sql() 入口
  校验只读 SQL（拦截 COPY/ATTACH/PRAGMA/SET/DDL/DML 及外部文件读取函数），
  同时禁止 duckdb.connect() 新建未受限连接；
- Parquet 惰性按需加载：通过 AST 分析用户代码是否引用 df_i，纯 SQL 查询不把
  整表反序列化到 Pandas 内存，保留 DuckDB 列式裁剪与谓词下推优势；
- 跨平台资源与并发限制：POSIX 使用 RLIMIT_AS/RLIMIT_CPU，Windows 使用 Win32
  Job Object 施加作业级内存、CPU 时间与进程数上限（并随句柄关闭清理进程树）；
  父进程通过信号量限制并发沙箱数；
- matplotlib/seaborn 强制 Agg 后端，子进程结束时自动把打开的 figure
  捕获为 PNG（经 charts.put_chart 入库，返回 chart_id 而非 base64）；
- 代码输出必须赋值给 result（DataFrame / Series / 标量 / 列表 / 字典），
  或至少生成一张图表。
"""
from __future__ import annotations

import ast
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from backend.charts import put_chart

EXEC_TIMEOUT_SECONDS = 15
SANDBOX_MEMORY_MB = int(os.environ.get("CHATBI_SANDBOX_MEMORY_MB", "1536") or "1536")
MAX_CONCURRENT_SANDBOXES = max(1, int(os.environ.get("CHATBI_MAX_CONCURRENT_SANDBOXES", "4") or "4"))
MAX_TABLE_ROWS = 100
MAX_CHARTS = 6
_RESULT_SENTINEL = "===CHATBI_RESULT==="
_SANDBOX_SEMAPHORE = threading.Semaphore(MAX_CONCURRENT_SANDBOXES)

_SANDBOX_PREAMBLE = '''
import builtins as _builtins, json as _json, sys as _sys, types as _types
import base64 as _base64, io as _io, os as _os

# matplotlib 字体/配置缓存重定向到沙箱临时目录（__CACHE_DIR__ 由父进程替换为字面量），
# 进程结束随临时目录一起销毁，不污染用户缓存。
_os.makedirs(__CACHE_DIR__, exist_ok=True)
_os.environ["MPLCONFIGDIR"] = __CACHE_DIR__

# 先全量导入白名单模块（连带其 stdlib 依赖进 sys.modules 缓存），再装守卫。
import pandas as pd
import numpy as np
import duckdb as _raw_duckdb
import math, statistics, datetime, json, re, itertools, functools, collections

# 绘图后端强制 Agg（子进程无 GUI，plt.show() 不会弹窗也不会阻塞），
# 并配置中文字体，图表在子进程结束时自动捕获为 PNG。
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# DuckDB 内存计算引擎：限制内存与线程，防止单次查询打满宿主机资源
_raw_con = _raw_duckdb.connect(":memory:")
_raw_con.execute("SET memory_limit='512MB'; SET threads=2;")
# 预热 .df()，让 DuckDB 在安装导入守卫前缓存 pandas/numpy 引用，避免 C++ 桥接触发守卫异常
_raw_con.execute("SELECT 1 AS _warmup").df()

# 数据集经 stdin 传入：支持 Parquet 路径（惰性按需加载）或内联 JSON（兼容直接传入 DataFrame）。
_RAW_INPUT = _json.load(_sys.stdin)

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

def _register_duck_alias(_con, _name, _obj, _is_parquet=False, _path=""):
    _aliases = [_name]
    if _name.startswith("df_"):
        _aliases.append("t_" + _name[3:])
    for _alias in _aliases:
        if not _alias.isidentifier():
            continue
        if _is_parquet:
            _escaped = _path.replace("'", "''")
            _con.execute(f"CREATE OR REPLACE VIEW {_alias} AS SELECT * FROM read_parquet('{_escaped}')")
        else:
            _con.register(_alias, _obj)

def _build_tables(_raw):
    _out = {}
    _allowed_paths = []
    if isinstance(_raw, dict) and ("__parquet__" in _raw or "__inline__" in _raw):
        _parquets = _raw.get("__parquet__") or {}
        _inlines = _raw.get("__inline__") or {}
        _eager_dfs = set(_raw.get("__eager_dfs__") or []) if "__eager_dfs__" in _raw else set(_parquets.keys())
    else:
        _parquets = {}
        _inlines = _raw or {}
        _eager_dfs = set()

    for _name, _meta in _parquets.items():
        _ppath = _os.path.realpath(_meta["path"]).replace("\\\\", "/")
        _allowed_paths.append(_ppath)
        _register_duck_alias(_raw_con, _name, None, _is_parquet=True, _path=_ppath)
        # 仅在用户代码实际引用 df_i 时才物化为 Pandas DataFrame，纯 SQL 查询保持 Parquet 惰性扫描
        if _name in _eager_dfs:
            _frame = _raw_con.execute("SELECT * FROM read_parquet(?)", [_ppath]).df()
            for _i, _dt in enumerate(_meta.get("dtypes") or []):
                if _dt == "category" and _i < len(_frame.columns):
                    try:
                        _frame.isetitem(_i, _frame.iloc[:, _i].astype("category"))
                    except Exception:
                        pass
            _out[_name] = _frame

    for _name, _t in _inlines.items():
        _frame = pd.DataFrame(_t["data"], columns=_t["columns"])
        for _i, _dt in enumerate(_t.get("dtypes") or []):
            try:
                _frame.isetitem(_i, _restore_dtype(_frame.iloc[:, _i], _dt))
            except Exception:
                pass  # 还原失败就保留推断出的 dtype，不影响其余列
        _out[_name] = _frame
        _register_duck_alias(_raw_con, _name, _frame, _is_parquet=False)
    return _out, _allowed_paths, _parquets

_LOADED_TABLES, _ALLOWED_PARQUET_PATHS, _PARQUET_META = _build_tables(_RAW_INPUT)
globals().update(_LOADED_TABLES)

# 锁死 DuckDB 外部文件与配置访问：只允许视图读取当前会话已授权的 Parquet 文件，禁止任意读写与重配
if _ALLOWED_PARQUET_PATHS:
    try:
        _quoted = ", ".join("'" + p.replace("'", "''") + "'" for p in dict.fromkeys(_ALLOWED_PARQUET_PATHS))
        _raw_con.execute(f"SET allowed_paths=[{_quoted}]")
        _raw_con.execute("SET enable_external_access=false")
        _raw_con.execute("SET lock_configuration=true")
    except Exception:
        # 兼容极老版本 DuckDB 不支持 allowed_paths 时，退化为内存表再关闭外部访问
        for _name, _meta in _PARQUET_META.items():
            _escaped = _os.path.realpath(_meta["path"]).replace("\\\\", "/").replace("'", "''")
            _aliases = [_name] + (["t_" + _name[3:]] if _name.startswith("df_") else [])
            for _alias in _aliases:
                if _alias.isidentifier():
                    _raw_con.execute(f"DROP VIEW IF EXISTS {_alias}")
                    _raw_con.execute(f"CREATE OR REPLACE TABLE {_alias} AS SELECT * FROM read_parquet('{_escaped}')")
        _raw_con.execute("SET enable_external_access=false")
        _raw_con.execute("SET lock_configuration=true")
else:
    _raw_con.execute("SET enable_external_access=false")
    _raw_con.execute("SET lock_configuration=true")

def _make_duck_api(_con, _remod, _typesmod):
    _ALLOWED_START = {
        "SELECT", "WITH", "FROM", "VALUES", "DESCRIBE", "DESC",
        "SHOW", "SUMMARIZE", "EXPLAIN", "PIVOT", "UNPIVOT", "TABLE",
    }
    _FORBIDDEN_KW = _remod.compile(
        r"\\b(COPY|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|SET|RESET|EXPORT|IMPORT|"
        r"CREATE|DROP|ALTER|INSERT|UPDATE|DELETE|MERGE|TRUNCATE|CALL|VACUUM|CHECKPOINT)\\b",
        _remod.IGNORECASE,
    )
    _FORBIDDEN_FN = _remod.compile(
        r"\\b(read_csv|read_csv_auto|read_parquet|parquet_scan|parquet_metadata|"
        r"parquet_schema|read_json|read_json_auto|read_json_objects|read_ndjson|"
        r"read_ndjson_auto|read_text|read_blob|glob|sniff_csv|http_get|"
        r"iceberg_scan|delta_scan|sqlite_scan|postgres_scan|mysql_scan|duckdb_settings)\\s*\\(",
        _remod.IGNORECASE,
    )
    _COMMENT_OR_STR = _remod.compile(
        r"--[^\\n]*|/\\*.*?\\*/|'(?:''|[^'])*'|\\"(?:\\"\\"|[^\\"])*\\"",
        _remod.DOTALL,
    )

    def _validate_sql(query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("SQL 查询不能为空。")
        stripped = _COMMENT_OR_STR.sub(" ", query).strip()
        stmts = [s.strip() for s in stripped.split(";") if s.strip()]
        if len(stmts) != 1:
            raise PermissionError("沙箱 SQL 仅允许执行单条只读查询语句。")
        body = stmts[0].lstrip("(").strip()
        head_match = _remod.match(r"([A-Za-z_]+)", body)
        head = head_match.group(1).upper() if head_match else ""
        if head not in _ALLOWED_START:
            raise PermissionError(f"沙箱 SQL 仅允许只读查询（SELECT/WITH 等），已拒绝：{head or '未知语句'}")
        bad_kw = _FORBIDDEN_KW.search(body)
        if bad_kw:
            raise PermissionError(f"沙箱 SQL 禁止写操作或管理语句：{bad_kw.group(1).upper()}")
        bad_fn = _FORBIDDEN_FN.search(body)
        if bad_fn:
            raise PermissionError(f"沙箱 SQL 禁止直接访问外部文件或系统函数：{bad_fn.group(1)}")

    def sql(query):
        """在受限 DuckDB 中执行只读 SQL 查询并返回 pandas.DataFrame。"""
        _validate_sql(query)
        return _con.execute(query).df()

    def _sql_rel(query):
        _validate_sql(query)
        return _con.sql(query)

    def _deny_connect(*args, **kwargs):
        raise PermissionError("沙箱禁止新建 DuckDB 连接，请直接使用内置 sql(...) 函数。")

    proxy = _typesmod.ModuleType("duckdb")
    proxy.sql = _sql_rel
    proxy.query = _sql_rel
    proxy.connect = _deny_connect
    return sql, proxy, {sql.__code__, _sql_rel.__code__, _validate_sql.__code__}

sql, duckdb, _DUCK_TRUSTED = _make_duck_api(_raw_con, re, _types)
_sys.modules["duckdb"] = duckdb
for _mod_key in list(_sys.modules.keys()):
    if _mod_key == "_duckdb" or _mod_key.startswith("duckdb."):
        del _sys.modules[_mod_key]

del _RAW_INPUT, _restore_dtype, _build_tables, _register_duck_alias
del _LOADED_TABLES, _ALLOWED_PARQUET_PATHS, _PARQUET_META
del _raw_duckdb, _raw_con, _make_duck_api, _types, _mod_key

# POSIX 平台施加子进程内存与 CPU 软硬上限（Windows 无 resource 模块时跳过）
try:
    import resource as _resource
    _mem_bytes = max(512, int(__MEMORY_MB__)) * 1024 * 1024
    _resource.setrlimit(_resource.RLIMIT_AS, (_mem_bytes, _mem_bytes))
    _cpu_limit = max(5, int(__CPU_SECONDS__))
    _resource.setrlimit(_resource.RLIMIT_CPU, (_cpu_limit, _cpu_limit))
    del _resource, _mem_bytes, _cpu_limit
except Exception:
    pass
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

def _make_guard(_sysmod, _real, _allowed, _marker, _trusted_codes):
    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        try:
            frame = _sysmod._getframe(1)
            caller = frame.f_globals
            code_obj = frame.f_code
        except Exception:
            caller = {}
            code_obj = None
        if code_obj not in _trusted_codes and caller.get(_marker) and (
            level or name.split(".")[0] not in _allowed or name.startswith("duckdb.")
        ):
            raise ImportError("沙箱禁止导入模块：" + repr(name) +
                              "（允许：" + ", ".join(sorted(_allowed)) + "）")
        return _real(name, globals, locals, fromlist, level)
    return _guarded_import

_builtins.__import__ = _make_guard(
    _sys, _builtins.__import__,
    {"pandas", "numpy", "duckdb", "math", "statistics", "datetime", "json",
     "re", "itertools", "functools", "collections", "matplotlib", "seaborn"},
    "__chatbi_user_marker__",
    _DUCK_TRUSTED)
del _DUCK_TRUSTED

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

# 交互式图表：用户代码把 ECharts option 赋给 chart_spec（dict 或 list[dict]），这里只做形状与体积校验
MAX_SPEC_BYTES = 512 * 1024

def _collect_specs():
    spec = globals().get("chart_spec")
    if spec is None:
        return []
    items = spec if isinstance(spec, list) else [spec]
    out = []
    for item in items[:%(max_charts)d]:
        if not isinstance(item, dict) or not item.get("series"):
            continue
        try:
            text = _json.dumps(item, ensure_ascii=False, default=str)
        except Exception:
            continue
        if len(text.encode("utf-8")) <= MAX_SPEC_BYTES:
            out.append(_json.loads(text))
    return out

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
_specs = _collect_specs()
if _r is None and not _charts and not _specs:
    _payload = {"ok": False, "error": "代码没有给 result 赋值，也没有生成图表（用 plt 绘图或给 chart_spec 赋值后会被自动捕获）。"}
else:
    _payload = {"ok": True}
    if _r is not None:
        _payload.update(_serialize(_r))
    else:
        _payload["kind"] = "none"
    if _charts:
        _payload["charts"] = _charts
    if _specs:
        _payload["specs"] = _specs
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


def _needed_dataframe_names(code: str, candidates: set[str]) -> set[str]:
    """静态分析用户代码是否实际引用了 df_i 变量，未引用时跳过 Parquet→Pandas 全量反序列化。"""
    if not candidates:
        return set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    loaded: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)
    if loaded & {"globals", "locals", "vars", "dir"}:
        return set(candidates)
    return candidates & loaded


def _create_windows_job(memory_mb: int, cpu_seconds: int):
    """Windows 下创建 Job Object，对沙箱子进程施加作业级内存、CPU 时间、进程数与级联清理上限。"""
    if sys.platform != "win32":
        return None, None
    try:
        import ctypes.wintypes as wt

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _BASIC_LIMIT(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wt.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wt.DWORD),
                ("SchedulingClass", wt.DWORD),
            ]

        class _EXTENDED_LIMIT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC_LIMIT),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32.CreateJobObjectW.restype = wt.HANDLE
        kernel32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
        kernel32.SetInformationJobObject.restype = wt.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wt.BOOL
        kernel32.CloseHandle.argtypes = [wt.HANDLE]
        kernel32.CloseHandle.restype = wt.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None, None

        info = _EXTENDED_LIMIT()
        info.BasicLimitInformation.LimitFlags = (
            0x00000002  # JOB_OBJECT_LIMIT_PROCESS_TIME
            | 0x00000008  # JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | 0x00000200  # JOB_OBJECT_LIMIT_JOB_MEMORY
            | 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info.BasicLimitInformation.ActiveProcessLimit = 8
        info.BasicLimitInformation.PerProcessUserTimeLimit = max(5, int(cpu_seconds)) * 10_000_000
        info.JobMemoryLimit = max(256, int(memory_mb)) * 1024 * 1024

        if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            kernel32.CloseHandle(job)
            return None, None
        return kernel32, job
    except Exception:
        return None, None


def _run_subprocess(cmd: list[str], stdin_data: str, env: dict[str, str],
                    timeout_s: int, memory_mb: int) -> tuple[int, str, str]:
    """启动一次性沙箱子进程并施加跨平台资源上限。"""
    kernel32, job = _create_windows_job(memory_mb, timeout_s + 1)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        if kernel32 is not None and job is not None:
            try:
                # 在写入 stdin 之前绑定 Job，子进程此时正阻塞等待 stdin，用户代码尚未运行
                kernel32.AssignProcessToJobObject(job, int(proc._handle))
            except Exception:
                pass
        try:
            stdout, stderr = proc.communicate(input=stdin_data, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.communicate(timeout=2)
            except Exception:
                pass
            raise
        return proc.returncode, stdout or "", stderr or ""
    finally:
        if kernel32 is not None and job is not None:
            try:
                kernel32.CloseHandle(job)
            except Exception:
                pass


def run_in_sandbox(code: str, datasets: dict[str, object] | None = None,
                   payload: str | None = None,
                   parquet_sources: dict[str, dict] | None = None) -> dict:
    """在一次性子进程中运行代码。

    datasets: {变量名: DataFrame}，变量名注入子脚本全局命名空间。
    payload: dumps_tables 产出的整段 JSON，传入时跳过重复序列化（同一数据集多轮复用）。
    parquet_sources: {变量名: {"path": str, "dtypes": list[str]}}，由子进程直接用 DuckDB 读取 Parquet；
      仅当用户代码引用 df_i 时才物化为 Pandas DataFrame，纯 SQL 查询保持惰性扫描。
    返回 {ok, kind?, table?/value?, stdout, error?}。
    """
    tmp = tempfile.mkdtemp(prefix="chatbi-sandbox-")
    try:
        script_path = _script_path_in(tmp)
        cache_dir = _mpl_cache_dir()
        preamble = (_SANDBOX_PREAMBLE
                    .replace("__CACHE_DIR__", json.dumps(cache_dir))
                    .replace("__READ_ROOTS__", json.dumps([cache_dir, _mpl_data_path()]))
                    .replace("__MEMORY_MB__", str(SANDBOX_MEMORY_MB))
                    .replace("__CPU_SECONDS__", str(EXEC_TIMEOUT_SECONDS + 1)))
        script = (preamble
                  + "\n\n# ---- LLM generated code ----\n" + code
                  + "\n\n# ---- epilogue ----\n" + _SANDBOX_EPILOGUE)
        script_path.write_text(script, encoding="utf-8")

        if parquet_sources:
            eager_dfs = sorted(_needed_dataframe_names(code, set(parquet_sources.keys())))
            stdin_data = json.dumps(
                {"__parquet__": parquet_sources, "__inline__": {}, "__eager_dfs__": eager_dfs},
                ensure_ascii=False,
            )
        elif payload is not None:
            stdin_data = payload
        else:
            stdin_data = dumps_tables(datasets or {})

        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        # -X utf8 而非依赖 PYTHONIOENCODING：-I 隐含 -E，会忽略环境变量
        cmd = [sys.executable, "-X", "utf8", "-I", str(script_path)]
        try:
            with _SANDBOX_SEMAPHORE:
                returncode, stdout, stderr = _run_subprocess(
                    cmd, stdin_data, env, EXEC_TIMEOUT_SECONDS, SANDBOX_MEMORY_MB
                )
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "",
                    "error": f"执行超时（>{EXEC_TIMEOUT_SECONDS}s），进程已终止。请简化计算逻辑。"}
        except OSError as exc:
            return {"ok": False, "stdout": "", "error": f"无法启动执行子进程：{exc}"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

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
            "error": f"子进程异常退出（exit={returncode}），可能超出内存限制。"}
