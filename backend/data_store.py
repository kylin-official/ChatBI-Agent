"""会话级数据集存储：解析上传的表格/JSON，保留 DataFrame 并生成 schema 摘要。"""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

ALLOWED_EXTENSIONS = {".csv", ".tsv", ".txt", ".json", ".jsonl", ".ndjson", ".xlsx"}
MAX_ROWS = 2_000_000  # DuckDB + Parquet 落盘后支持百万级行数据
DATASETS_DIR = Path(__file__).resolve().parent / "data" / "datasets"
_SAFE_ID_RE = re.compile(r"^[0-9a-zA-Z_-]{1,64}$")

_SAMPLES = 3
_MAX_ENUM_VALUES = 20  # 唯一值不超过该数时，把全部取值告诉模型
_TOP_VALUES = 5

# 扩展名 -> 首选分隔符；首选解析不出多列时才嗅探其他候选
_DELIMITED_EXTENSIONS = {".csv": ",", ".tsv": "\t", ".txt": ","}
_SNIFF_CANDIDATES = (",", ";", "\t", "|")
_JSONL_EXTENSIONS = {".jsonl", ".ndjson"}


class DataParseError(ValueError):
    pass


@dataclass
class Dataset:
    dataset_id: str
    name: str
    df: pd.DataFrame | None
    columns: list[dict] = field(default_factory=list)
    note: str = ""
    dtypes: list[str] = field(default_factory=list)
    parquet_path: Path | None = None
    payload: str | None = None  # 兼容旧路径：传给沙箱的 JSON 缓存
    rows: int = 0
    cols: int = 0

    def __post_init__(self) -> None:
        if self.df is not None:
            self.rows = int(self.df.shape[0])
            self.cols = int(self.df.shape[1])
            if not self.dtypes:
                self.dtypes = [str(dt) for dt in self.df.dtypes]

    def ensure_df(self) -> pd.DataFrame:
        if self.df is None and self.parquet_path and self.parquet_path.exists():
            con = duckdb.connect(":memory:")
            try:
                loaded = con.execute(
                    "SELECT * FROM read_parquet(?)", [str(self.parquet_path)]
                ).df()
            finally:
                con.close()
            for i, dt in enumerate(self.dtypes):
                if dt == "category" and i < len(loaded.columns):
                    try:
                        loaded.isetitem(i, loaded.iloc[:, i].astype("category"))
                    except Exception:
                        pass
            self.df = loaded
        assert self.df is not None
        return self.df

    def summary(self) -> dict:
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "rows": self.rows,
            "cols": self.cols,
            "columns": self.columns,
            "note": self.note,
        }


def _describe(df: pd.DataFrame) -> list[dict]:
    """生成列画像：dtype、缺失数、唯一值数、取值范围/枚举/高频取值。

    模型只看得到 schema，看不到数据本身；不给取值范围和枚举值时，它只能靠猜列名
    和取值大小写，这是生成代码报错的主要来源之一。
    """
    cols = []
    for col in df.columns:
        series = df[col]
        nulls = int(series.isna().sum())
        nunique = int(series.nunique(dropna=True))
        info = {
            "name": str(col),
            "dtype": str(series.dtype),
            "nulls": nulls,
            "nunique": nunique,
            "samples": [_json_safe(v) for v in series.dropna().head(_SAMPLES).tolist()],
        }
        if nunique:
            if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                info["min"] = _json_safe(series.min())
                info["max"] = _json_safe(series.max())
            elif pd.api.types.is_datetime64_any_dtype(series):
                info["min"] = _json_safe(series.min())
                info["max"] = _json_safe(series.max())
            elif nunique <= _MAX_ENUM_VALUES:
                info["values"] = sorted({str(v) for v in series.dropna().unique().tolist()})
            else:
                info["top"] = [str(v) for v in series.value_counts().head(_TOP_VALUES).index.tolist()]
        cols.append(info)
    return cols


def _json_safe(v):
    if v is None:
        return None
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return None
    if isinstance(v, (int, float, str, bool)):
        return v
    if hasattr(v, "item"):  # numpy 标量
        try:
            return _json_safe(v.item())
        except Exception:
            pass
    return str(v)


def _frame_from_json(payload) -> pd.DataFrame:
    """支持记录数组、二维数组、列字典（对象字典）、一维数组四种 JSON 形态。"""
    if isinstance(payload, list):
        if not payload:
            raise DataParseError("JSON 数组为空。")
        if all(isinstance(row, list) for row in payload):
            return pd.DataFrame(payload, columns=[f"c{i}" for i in range(len(payload[0]))])
        if all(isinstance(row, dict) for row in payload):
            return pd.json_normalize(payload)
        if all(not isinstance(row, (dict, list)) for row in payload):
            return pd.DataFrame({"value": payload})  # 一维数组
        raise DataParseError("JSON 数组元素类型不一致，仅支持对象数组、二维数组或一维标量数组。")
    if isinstance(payload, dict):
        values = list(payload.values())
        # {"data": [{...}, ...]} 包装必须先于列字典判断：单键字典的值也是 list，
        # 落到列字典分支会被解析成 1 列 object。
        if len(payload) == 1 and values[0] and all(isinstance(r, dict) for r in values[0]):
            return pd.json_normalize(values[0])
        if values and all(isinstance(v, list) for v in values):
            return pd.DataFrame(payload)  # 列字典
        try:
            return pd.json_normalize(payload)
        except Exception as exc:
            raise DataParseError(f"无法把该 JSON 对象解析成二维表：{exc}") from exc
    raise DataParseError("仅支持以数组或对象为根节点的 JSON 数据。")


def _decode_text(raw: bytes) -> str:
    """尝试 UTF-8 (含 BOM) / GB18030 / UTF-16 解码，兼容 Windows Excel 导出。"""
    for encoding in ("utf-8-sig", "gb18030", "utf-16"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DataParseError("无法识别文件编码（已尝试 UTF-8 / GB18030 / UTF-16）。")


def _probe_fields(text: str, sep: str, limit: int = 50) -> int | None:
    """统计该分隔符下的列数；前若干行字段数不一致时返回 None（说明不是这个分隔符）。"""
    try:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep)
        counts = [len(row) for _, row in zip(range(limit), reader) if row]
    except csv.Error:
        return None
    if not counts or len(set(counts)) != 1:
        return None
    return counts[0]


def _pick_separator(text: str, preferred: str) -> str:
    """首选分隔符解析出多列就直接用它，只有单列（或字段数不齐）才嗅探其他候选。

    这样「逗号分隔但字段内含分号」的文件不会被误判成分号分隔。
    """
    best, best_n = preferred, _probe_fields(text, preferred) or 1
    if best_n > 1:
        return best
    for sep in _SNIFF_CANDIDATES:
        if sep == preferred:
            continue
        n = _probe_fields(text, sep)
        if n and n > best_n:
            best, best_n = sep, n
    return best


def _read_delimited(raw: bytes, preferred: str) -> pd.DataFrame:
    text = _decode_text(raw)
    return pd.read_csv(io.StringIO(text, newline=""), sep=_pick_separator(text, preferred))


def _read_jsonl(raw: bytes) -> list:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataParseError(f"JSON Lines 必须是 UTF-8 编码：{exc}") from exc
    records = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DataParseError(f"第 {lineno} 行不是合法 JSON：{exc}") from exc
    if not records:
        raise DataParseError("JSON Lines 文件没有任何记录。")
    return records


def _read_excel(raw: bytes) -> tuple[pd.DataFrame, str]:
    try:
        import openpyxl  # noqa: F401
    except ImportError as exc:
        raise DataParseError("解析 .xlsx 需要 openpyxl 依赖，请先执行 pip install openpyxl。") from exc
    book = pd.ExcelFile(io.BytesIO(raw), engine="openpyxl")
    try:
        sheets = list(book.sheet_names)
        df = book.parse(sheet_name=sheets[0])
    finally:
        book.close()
    note = ""
    if len(sheets) > 1:
        note = (f"工作簿含 {len(sheets)} 个工作表，已读取第一个「{sheets[0]}」；"
                f"其余未读取：{'、'.join(sheets[1:])}。")
    return df, note


def parse_upload_detailed(filename: str, raw: bytes) -> tuple[pd.DataFrame, str]:
    """解析上传文件，返回 (DataFrame, 提示信息)。提示信息目前用于多工作表说明。"""
    suffix = Path(filename).suffix.lower()
    note = ""
    if suffix in _DELIMITED_EXTENSIONS:
        try:
            df = _read_delimited(raw, _DELIMITED_EXTENSIONS[suffix])
        except DataParseError:
            raise
        except Exception as exc:
            raise DataParseError(f"{suffix} 解析失败：{exc}") from exc
    elif suffix == ".json":
        try:
            payload = json.loads(raw.decode("utf-8-sig"))
        except Exception as exc:
            raise DataParseError(f"JSON 解析失败：{exc}") from exc
        try:
            df = _frame_from_json(payload)
        except DataParseError:
            raise
        except Exception as exc:
            raise DataParseError(f"JSON 转表格失败：{exc}") from exc
    elif suffix in _JSONL_EXTENSIONS:
        try:
            df = _frame_from_json(_read_jsonl(raw))
        except DataParseError:
            raise
        except Exception as exc:
            raise DataParseError(f"JSON Lines 转表格失败：{exc}") from exc
    elif suffix == ".xlsx":
        try:
            df, note = _read_excel(raw)
        except DataParseError:
            raise
        except Exception as exc:
            raise DataParseError(f"Excel 解析失败：{exc}") from exc
    else:
        raise DataParseError(f"不支持的文件类型，仅支持 {sorted(ALLOWED_EXTENSIONS)}。")

    if df.empty:
        raise DataParseError("解析结果为空表。")
    if len(df) > MAX_ROWS:
        raise DataParseError(f"数据行数超过上限 {MAX_ROWS}，请先聚合或拆分。")
    return df, note


def parse_upload(filename: str, raw: bytes) -> pd.DataFrame:
    return parse_upload_detailed(filename, raw)[0]


def _write_parquet(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    try:
        con.register("_upload_df", df)
        con.execute("COPY _upload_df TO ? (FORMAT PARQUET)", [str(target)])
    finally:
        con.close()


class DatasetStore:
    def __init__(self, base_dir: Path | None = None) -> None:
        self._sessions: dict[str, dict[str, Dataset]] = {}
        self._base_dir = base_dir
        self._lock = threading.RLock()

    @property
    def base_dir(self) -> Path:
        return self._base_dir if self._base_dir is not None else DATASETS_DIR

    def _session_dir(self, session_id: str) -> Path:
        if _SAFE_ID_RE.match(session_id):
            return self.base_dir / session_id
        return self.base_dir / uuid.uuid5(uuid.NAMESPACE_OID, session_id).hex

    def _save_manifest(self, session_id: str) -> None:
        sdir = self._session_dir(session_id)
        items = self._sessions.get(session_id, {})
        if not items:
            manifest = sdir / "manifest.json"
            if manifest.exists():
                manifest.unlink()
            return
        sdir.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "dataset_id": ds.dataset_id,
                "name": ds.name,
                "rows": ds.rows,
                "cols": ds.cols,
                "columns": ds.columns,
                "dtypes": ds.dtypes,
                "note": ds.note,
                "parquet_file": ds.parquet_path.name if ds.parquet_path else "",
            }
            for ds in items.values()
        ]
        (sdir / "manifest.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    def _load_session(self, session_id: str) -> dict[str, Dataset]:
        if session_id in self._sessions:
            return self._sessions[session_id]
        sdir = self._session_dir(session_id)
        manifest = sdir / "manifest.json"
        if not manifest.exists():
            return {}
        try:
            records = json.loads(manifest.read_text(encoding="utf-8"))
        except Exception:
            return {}
        loaded: dict[str, Dataset] = {}
        for rec in records:
            did = rec.get("dataset_id")
            pfile = rec.get("parquet_file") or ""
            ppath = (sdir / pfile) if pfile else None
            if not did or not ppath or not ppath.exists():
                continue
            loaded[did] = Dataset(
                dataset_id=did,
                name=rec.get("name", ""),
                df=None,
                columns=rec.get("columns") or [],
                note=rec.get("note", ""),
                dtypes=rec.get("dtypes") or [],
                parquet_path=ppath,
                rows=int(rec.get("rows") or 0),
                cols=int(rec.get("cols") or 0),
            )
        if loaded:
            self._sessions[session_id] = loaded
        return loaded

    def add(self, session_id: str, filename: str, raw: bytes) -> Dataset:
        df, note = parse_upload_detailed(filename, raw)
        dataset_id = uuid.uuid4().hex[:12]
        ppath = self._session_dir(session_id) / f"{dataset_id}.parquet"
        _write_parquet(df, ppath)
        dataset = Dataset(
            dataset_id=dataset_id,
            name=filename,
            df=df,
            columns=_describe(df),
            note=note,
            parquet_path=ppath,
        )
        with self._lock:
            self._load_session(session_id)
            self._sessions.setdefault(session_id, {})[dataset.dataset_id] = dataset
            self._save_manifest(session_id)
        return dataset

    def get(self, session_id: str, dataset_id: str) -> Dataset | None:
        with self._lock:
            return self._load_session(session_id).get(dataset_id)

    def list(self, session_id: str) -> list[dict]:
        with self._lock:
            return [ds.summary() for ds in self._load_session(session_id).values()]

    def remove(self, session_id: str, dataset_id: str) -> bool:
        with self._lock:
            items = self._load_session(session_id)
            ds = items.pop(dataset_id, None)
            if ds is None:
                return False
            if ds.parquet_path and ds.parquet_path.exists():
                try:
                    ds.parquet_path.unlink()
                except OSError:
                    pass
            self._save_manifest(session_id)
            return True

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            sdir = self._session_dir(session_id)
            if sdir.exists():
                shutil.rmtree(sdir, ignore_errors=True)


store = DatasetStore()
