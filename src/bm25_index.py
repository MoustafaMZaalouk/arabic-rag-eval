"""BM25 index over the passage pool, using SQLite FTS5 (Python standard
library). FTS5's bm25() is the Okapi BM25 ranking function.

Normalized passage text goes into the index; normalized question terms become
an OR query. Ties are broken by passage id so results are deterministic.
"""

import sqlite3

from src.arabic_norm import tokens


class BM25Index:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)

    def build(self, pool: dict) -> None:
        cur = self.conn.cursor()
        cur.execute('DROP TABLE IF EXISTS fts')
        cur.execute("CREATE VIRTUAL TABLE fts USING fts5(pid UNINDEXED, norm_text, tokenize='unicode61')")
        cur.executemany(
            'INSERT INTO fts (pid, norm_text) VALUES (?, ?)',
            [(pid, entry['norm']) for pid, entry in sorted(pool.items())],
        )
        self.conn.commit()

    def search(self, question: str, k: int = 10, exclude=frozenset()) -> list:
        """Return [(pid, rank)], best first. FTS5 bm25() ranks lower = better."""
        terms = tokens(question)
        if not terms:
            return []
        match = ' OR '.join('"%s"' % t for t in terms)
        sql = 'SELECT pid, bm25(fts) AS r FROM fts WHERE fts MATCH ?'
        params = [match]
        if exclude:
            placeholders = ','.join('?' * len(exclude))
            sql += ' AND pid NOT IN (%s)' % placeholders
            params.extend(sorted(exclude))
        sql += ' ORDER BY r, pid LIMIT ?'
        params.append(k)
        return self.conn.execute(sql, params).fetchall()

    def close(self) -> None:
        self.conn.close()
