import unittest

from scripts import db


class FakeInfo:
    def __init__(self, transaction_status=0):
        self.transaction_status = transaction_status


class FakeConnection:
    def __init__(self, transaction_status=0):
        self.closed = False
        self.broken = False
        self.info = FakeInfo(transaction_status=transaction_status)
        self.rollbacks = 0
        self.closes = 0

    def rollback(self):
        self.rollbacks += 1
        self.info.transaction_status = 0

    def close(self):
        self.closes += 1
        self.closed = True


class ConnectionPoolTests(unittest.TestCase):
    def test_lazy_creation_and_reuse(self):
        created = []

        def connect():
            conn = FakeConnection()
            created.append(conn)
            return conn

        pool = db.ConnectionPool(max_size=2, connect_fn=connect)
        self.assertEqual(len(created), 0)

        with pool.connection() as c1:
            self.assertIs(c1, created[0])
        with pool.connection() as c2:
            self.assertIs(c2, created[0])
        self.assertEqual(len(created), 1)
        pool.close()
        self.assertEqual(created[0].closes, 1)

    def test_rolls_back_dirty_transaction_on_return(self):
        conn = FakeConnection(transaction_status=2)
        pool = db.ConnectionPool(max_size=1, connect_fn=lambda: conn)

        with pool.connection() as borrowed:
            self.assertIs(borrowed, conn)
        self.assertEqual(conn.rollbacks, 1)
        self.assertEqual(conn.closes, 0)
        pool.close()

    def test_evicts_closed_connection_from_idle_queue(self):
        conns = [FakeConnection(), FakeConnection()]
        idx = 0

        def connect():
            nonlocal idx
            conn = conns[idx]
            idx += 1
            return conn

        pool = db.ConnectionPool(max_size=2, connect_fn=connect)
        with pool.connection() as c1:
            self.assertIs(c1, conns[0])
        conns[0].closed = True
        with pool.connection() as c2:
            self.assertIs(c2, conns[1])
        pool.close()
        self.assertEqual(conns[1].closes, 1)

    def test_init_and_close_pool_are_lazy(self):
        with unittest.mock.patch("scripts.db._connect") as connect:
            db.init_pool(max_size=2)
            connect.assert_not_called()
            db.close_pool()


if __name__ == "__main__":
    unittest.main()
