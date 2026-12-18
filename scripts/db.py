import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def get_connection():
    if database_url := os.getenv("DATABASE_URL"):
        return psycopg.connect(database_url, connect_timeout=5)
    return psycopg.connect(
        user=os.getenv("POSTGRES_USER", "flights"),
        password=os.getenv("POSTGRES_PASSWORD", "flights"),
        host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "flights"),
        connect_timeout=5,
    )
