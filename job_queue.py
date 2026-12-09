"""Persistent message queue for the offline recovery example."""

import time


def setup(db):
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS cursor(bot INTEGER PRIMARY KEY, next_id INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS subscription(bot INTEGER PRIMARY KEY, started_at INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs(bot INTEGER, msg INTEGER, topic INTEGER NOT NULL, stamp INTEGER NOT NULL,
            command INTEGER NOT NULL, mode TEXT NOT NULL, action TEXT NOT NULL, draft TEXT, attempts INTEGER NOT NULL DEFAULT 0,
            ready_after INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(bot,msg));
        CREATE INDEX IF NOT EXISTS job_queue ON jobs(bot,action,ready_after,msg);
    """)


def claim(db, bot):
    with db:
        return db.execute(
            """update jobs set action='working',attempts=attempts+1 where rowid=(
          select rowid from jobs where bot=? and action='pending' and ready_after<=?
          order by ready_after,msg limit 1) returning msg,topic,stamp,command,mode,attempts,draft""",
            (bot, int(time.time())),
        ).fetchone()


def mark(db, bot, ident, state, *, draft=None, delay=0):
    with db:
        db.execute(
            "update jobs set action=?,draft=?,ready_after=? where bot=? and msg=?",
            (state, draft, int(time.time()) + delay, bot, ident),
        )


def enqueue(db, bot, message):
    with db:
        db.execute(
            "insert or ignore into jobs(bot,msg,topic,stamp,command,mode,action) "
            "values(?,?,0,0,0,'demo','pending')",
            (bot, message),
        )


def recover(db, bot):
    with db:
        db.execute(
            "update jobs set action='pending' where bot=? and action='working'", (bot,)
        )
