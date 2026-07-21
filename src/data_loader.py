from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger("loan-risk")
OLE_SIGNATURE = bytes.fromhex("D0CF11E0A1B11AE1")
ZIP_SIGNATURE = b"PK\x03\x04"


@dataclass(frozen=True)
class FileInfo:
    path: Path
    kind: str
    encoding: str | None = None
    delimiter: str | None = None


def find_data_file(data_dir: Path, stem: str) -> Path:
    """按文件名主干查找数据，不依赖显示扩展名。"""
    if not data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")
    candidates = [p for p in data_dir.iterdir() if p.is_file() and p.stem.lower() == stem.lower()]
    if not candidates:
        # 无扩展名文件的 stem 本身就是完整文件名。
        candidates = [p for p in data_dir.iterdir() if p.is_file() and p.name.lower() == stem.lower()]
    if not candidates:
        raise FileNotFoundError(f"在 {data_dir} 中找不到 {stem}（支持无扩展名/.csv/.xls/.xlsx 等）")
    preferred = sorted(candidates, key=lambda p: ({".parquet": 9, ".csv": 0, ".xls": 1, ".xlsx": 2}.get(p.suffix.lower(), 5), p.name))
    return preferred[0]


def _head(path: Path, size: int = 8192) -> bytes:
    with path.open("rb") as handle:
        return handle.read(size)


def detect_file_format(path: Path) -> FileInfo:
    """根据签名识别 OLE/OOXML，否则探测文本编码与分隔符。"""
    raw = _head(path)
    if raw.startswith(OLE_SIGNATURE):
        return FileInfo(path, "excel_ole")
    if raw.startswith(ZIP_SIGNATURE):
        return FileInfo(path, "excel_ooxml")
    encodings = ("utf-8-sig", "utf-8", "gb18030", "latin1")
    text = None
    encoding = None
    for candidate in encodings:
        try:
            text = raw.decode(candidate)
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue
    if text is None or encoding is None:
        raise ValueError(f"无法识别文本编码或 Excel 签名: {path}")
    try:
        delimiter = csv.Sniffer().sniff(text, delimiters=",\t;|").delimiter
    except csv.Error:
        delimiter = "," if text.count(",") >= text.count("\t") else "\t"
    return FileInfo(path, "text", encoding, delimiter)


def _read_source(info: FileInfo, nrows: int | None = None) -> pd.DataFrame:
    if info.kind == "excel_ole":
        return pd.read_excel(info.path, engine="xlrd", nrows=nrows)
    if info.kind == "excel_ooxml":
        return pd.read_excel(info.path, engine="openpyxl", nrows=nrows)
    return pd.read_csv(info.path, sep=info.delimiter, encoding=info.encoding, nrows=nrows, low_memory=False)


def read_table(path: Path, cache_dir: Path, use_cache: bool = True) -> tuple[pd.DataFrame, FileInfo]:
    """先小样本确认读取方式，再读全量并维护带源文件时间戳的 Parquet 缓存。"""
    info = detect_file_format(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{path.stem}.parquet"
    meta_path = cache_dir / f"{path.stem}.meta.json"
    source_signature = {"path": str(path.resolve()), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
    if use_cache and cache_path.exists() and meta_path.exists():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")) == source_signature:
                LOGGER.info("使用 Parquet 缓存: %s", cache_path)
                return pd.read_parquet(cache_path), info
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.warning("缓存元数据不可用，将重新读取源文件: %s", exc)
    preview = _read_source(info, nrows=5)
    if preview.empty or len(preview.columns) < 2:
        raise ValueError(f"小样本试读失败或字段数异常: {path}")
    LOGGER.info("检测到 %s，真实格式=%s，编码=%s，分隔符=%r", path, info.kind, info.encoding, info.delimiter)
    frame = _read_source(info)
    frame.to_parquet(cache_path, index=False)
    meta_path.write_text(json.dumps(source_signature, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("已缓存为 Parquet: %s", cache_path)
    return frame, info


def load_datasets(data_dir: Path, sample_rows: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, FileInfo]]:
    """加载三份数据；feature.pkl 始终不会被发现或反序列化。"""
    cache_dir = data_dir / ".parquet_cache"
    paths = {name: find_data_file(data_dir, name) for name in ("train", "testA", "sample_submit")}
    loaded = {name: read_table(path, cache_dir) for name, path in paths.items()}
    train, test, sample = (loaded[name][0] for name in ("train", "testA", "sample_submit"))
    if sample_rows is not None:
        if sample_rows < 20:
            raise ValueError("--sample-rows 至少为 20，以保证分层划分和三模型训练可执行")
        train = train.head(sample_rows).copy()
        # 调试时也限制测试集，且同步截取模板，便于快速端到端验证。
        test = test.head(sample_rows).copy()
        sample = sample.head(len(test)).copy()
        LOGGER.info("调试采样: train=%d, test=%d", len(train), len(test))
    infos = {name: loaded[name][1] for name in loaded}
    for name, frame in (("train", train), ("testA", test), ("sample_submit", sample)):
        LOGGER.info("%s 形状: %s", name, frame.shape)
    return train, test, sample, infos
