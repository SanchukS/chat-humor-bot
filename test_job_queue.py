import sqlite3

from job_queue import claim, enqueue, mark, recover, setup


def test_recovery_after_worker_restart(tmp_path):
    path = tmp_path / "queue.sqlite3"
    db = sqlite3.connect(path)
    setup(db)
    enqueue(db, 1, 42)
    assert claim(db, 1)[0] == 42
    db.close()

    db = sqlite3.connect(path)
    try:
        recover(db, 1)
        enqueue(db, 1, 42)
        retry = claim(db, 1)
        assert retry[0] == 42 and retry[5] == 2
        mark(db, 1, 42, "sent")
        enqueue(db, 1, 42)
        assert claim(db, 1) is None
        assert db.execute("select count(*) from jobs").fetchone() == (1,)
    finally:
        db.close()
