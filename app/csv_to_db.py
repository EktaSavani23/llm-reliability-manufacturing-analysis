from __future__ import annotations

from pathlib import Path
import pandas as pd
import sqlite3

from utils import sanitize_table_name


def csv_to_sqlite(csv_path: str, db_path: str, table_name: str | None = None) -> str:
    csv_file = Path(csv_path)
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_file)
    resolved_table = sanitize_table_name(table_name or csv_file.stem)

    with sqlite3.connect(db_file) as con:
        df.to_sql(resolved_table, con, if_exists="replace", index=False)

    return resolved_table
