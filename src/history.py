from contextlib import closing
import sqlite3

import pandas as pd

from .config import CUSTOM

PATH = CUSTOM / "history.sqlite3"


def connect():
    PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(PATH)
    db.execute("""CREATE TABLE IF NOT EXISTS predictions (
        timestamp TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
        source TEXT, gesture TEXT, confidence REAL, model TEXT)""")
    return db


def record(source, gesture, confidence, model):
    with closing(connect()) as db, db:
        db.execute("INSERT INTO predictions(source, gesture, confidence, model) VALUES (?, ?, ?, ?)",
                   (source, gesture, confidence, model))


def read():
    with closing(connect()) as db:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY timestamp DESC, rowid DESC", db)


def clear():
    with closing(connect()) as db, db:
        db.execute("DELETE FROM predictions")
