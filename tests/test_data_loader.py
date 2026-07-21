from pathlib import Path

import pandas as pd

from src.data_loader import detect_file_format, read_table


def test_detect_and_read_csv(tmp_path: Path) -> None:
    path = tmp_path / "train.xls"
    path.write_text("id\tisDefault\n1\t0\n2\t1\n", encoding="utf-8")
    info = detect_file_format(path)
    assert info.kind == "text"
    assert info.delimiter == "\t"
    frame, _ = read_table(path, tmp_path / "cache")
    assert frame.shape == (2, 2)
    assert (tmp_path / "cache" / "train.parquet").exists()
