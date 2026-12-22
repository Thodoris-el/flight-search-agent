from contextlib import contextmanager
import os
from pathlib import Path
import queue
import threading

import psycopg
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def _connect():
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


class ConnectionPool:
    """Lightweight thread-safe lazy PostgreSQL connection pool with no extra dependencies."""

    def __init__(self, max_size: int = 10, connect_fn=None):
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise ValueError("max_size must be a positive integer")
        self._max_size = max_size
        self._connect_fn = connect_fn or _connect
        self._idle: queue.LifoQueue = queue.LifoQueue(maxsize=max_size)
        self._lock = threading.Lock()
        self._open_count = 0
        self._closed = False

    def _safe_close(self, connection) -> None:
        try:
            if not getattr(connection, "closed", False):
                connection.close()
        except Exception:
            pass

    def _acquire(self):
        while True:
            with self._lock:
                if self._closed:
                    raise RuntimeError("Connection pool is closed")
            try:
                connection = self._idle.get_nowait()
            except queue.Empty:
                break
            if getattr(connection, "closed", False) or getattr(connection, "broken", False):
                with self._lock:
                    self._open_count = max(0, self._open_count - 1)
                self._safe_close(connection)
                continue
            return connection

        create_new = False
        with self._lock:
            if self._closed:
                raise RuntimeError("Connection pool is closed")
            if self._open_count < self._max_size:
                self._open_count += 1
                create_new = True

        if create_new:
            try:
                return self._connect_fn()
            except Exception:
                with self._lock:
                    self._open_count = max(0, self._open_count - 1)
                raise

        # Pool is at capacity: wait for a connection to be returned.
        while True:
            connection = self._idle.get()
            with self._lock:
                if self._closed:
                    self._open_count = max(0, self._open_count - 1)
                    self._safe_close(connection)
                    raise RuntimeError("Connection pool is closed")
            if getattr(connection, "closed", False) or getattr(connection, "broken", False):
                with self._lock:
                    self._open_count = max(0, self._open_count - 1)
                self._safe_close(connection)
                return self._acquire()
            return connection

    def _release(self, connection, *, discard: bool = False) -> None:
        should_close = discard
        if not should_close:
            if getattr(connection, "closed", False) or getattr(connection, "broken", False):
                should_close = True
            else:
                try:
                    info = getattr(connection, "info", None)
                    tx_status = getattr(info, "transaction_status", None) if info is not None else None
                    # psycopg.pq.TransactionStatus.IDLE == 0
                    if tx_status is not None and tx_status != 0:
                        connection.rollback()
                    elif tx_status is None:
                        connection.rollback()
                except Exception:
                    should_close = True

        if not should_close:
            with self._lock:
                if self._closed:
                    should_close = True
                else:
                    try:
                        self._idle.put_nowait(connection)
                        return
                    except queue.Full:
                        should_close = True

        with self._lock:
            self._open_count = max(0, self._open_count - 1)
        self._safe_close(connection)

    @contextmanager
    def connection(self):
        conn = self._acquire()
        discard = False
        try:
            yield conn
        except Exception:
            try:
                if not getattr(conn, "closed", False) and not getattr(conn, "broken", False):
                    conn.rollback()
                else:
                    discard = True
            except Exception:
                discard = True
            raise
        finally:
            self._release(conn, discard=discard)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        while True:
            try:
                connection = self._idle.get_nowait()
            except queue.Empty:
                break
            with self._lock:
                self._open_count = max(0, self._open_count - 1)
            self._safe_close(connection)


_pool_lock = threading.Lock()
_pool: ConnectionPool | None = None


def init_pool(max_size: int = 10) -> ConnectionPool:
    """Register a lazy connection pool (no TCP connections are opened here)."""
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.close()
        _pool = ConnectionPool(max_size=max_size)
        return _pool


def close_pool() -> None:
    """Close and clear the active connection pool."""
    global _pool
    with _pool_lock:
        pool = _pool
        _pool = None
    if pool is not None:
        pool.close()


def get_connection():
    """Borrow a pooled connection when the pool is active, else open a direct connection."""
    with _pool_lock:
        pool = _pool
    if pool is not None:
        return pool.connection()
    return _connect()
