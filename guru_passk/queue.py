"""Atomic local SQLite queue; GPU generation and CPU grading are separate."""
import json
import sqlite3
import time
from guru_passk.config import ROOT


def connection(root=ROOT):
    db=sqlite3.connect(root/'tasks.sqlite',timeout=60,isolation_level=None)
    db.row_factory=sqlite3.Row
    db.execute('PRAGMA busy_timeout=60000')
    return db


def initialize(tasks, root=ROOT):
    db=connection(root)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE tasks (id TEXT PRIMARY KEY, priority INTEGER, family TEXT, policy TEXT, benchmark TEXT, indices TEXT, status TEXT, owner TEXT, attempts INTEGER DEFAULT 0, updated REAL, error TEXT)')
    db.execute('BEGIN IMMEDIATE')
    db.executemany('INSERT INTO tasks (id,priority,family,policy,benchmark,indices,status,updated) VALUES (?,?,?,?,?,?,?,?)',
        [(t['id'],i,t['family'],t['policy'],t['benchmark'],json.dumps(t['indices']),'pending',time.time()) for i,t in enumerate(tasks)])
    db.execute('COMMIT')
    db.close()


def claim(role, owner, affinity=None, root=ROOT):
    before,after=('pending','running') if role=='generate' else ('generated','scoring')
    db=connection(root)
    try:
        db.execute('BEGIN IMMEDIATE')
        if role == 'generate' and db.execute(
                'SELECT 1 FROM sqlite_master WHERE type="table" AND name="retired_workers"').fetchone():
            if db.execute('SELECT 1 FROM retired_workers WHERE owner=?',(owner,)).fetchone():
                db.execute('COMMIT');return None
        row=db.execute('SELECT * FROM tasks WHERE status=? ORDER BY CASE WHEN family=? THEN 0 ELSE 1 END,priority LIMIT 1',(before,affinity or '')).fetchone()
        if row is None:
            db.execute('COMMIT');return None
        db.execute('UPDATE tasks SET status=?,owner=?,updated=?,attempts=attempts+1 WHERE id=?',
                   (after,owner,time.time(),row['id']))
        db.execute('COMMIT')
        result=dict(row);result['indices']=json.loads(result['indices']);return result
    finally:
        db.close()


def claim_same_policy(owner, policy, root=ROOT):
    """Extend a rolling pool without changing its adapter or claiming a task twice."""
    db=connection(root)
    try:
        db.execute('BEGIN IMMEDIATE')
        if db.execute('SELECT 1 FROM sqlite_master WHERE type="table" AND name="retired_workers"').fetchone():
            if db.execute('SELECT 1 FROM retired_workers WHERE owner=?',(owner,)).fetchone():
                db.execute('COMMIT');return None
        row=db.execute('SELECT * FROM tasks WHERE status="pending" AND policy=? ORDER BY priority LIMIT 1',
                       (policy,)).fetchone()
        if row is None:
            db.execute('COMMIT');return None
        db.execute('UPDATE tasks SET status="running",owner=?,updated=?,attempts=attempts+1 WHERE id=?',
                   (owner,time.time(),row['id']))
        db.execute('COMMIT')
        result=dict(row);result['indices']=json.loads(result['indices']);return result
    finally:
        db.close()


def retire_workers(owners, root=ROOT):
    """Retire legacy workers at their next claim, after saving their current task.

    The trigger also protects processes running the old claim implementation.
    Its ABORT rolls back their new claim, so no task or completed response is lost.
    """
    db=connection(root)
    try:
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS retired_workers (owner TEXT PRIMARY KEY)')
        db.executemany('INSERT OR IGNORE INTO retired_workers VALUES (?)',[(owner,) for owner in owners])
        db.execute('''CREATE TRIGGER IF NOT EXISTS retire_legacy_generator
                      BEFORE UPDATE OF status ON tasks
                      WHEN NEW.status="running" AND NEW.owner IN (SELECT owner FROM retired_workers)
                      BEGIN SELECT RAISE(ABORT, 'Worker retired after completing its saved task'); END''')
        db.execute('COMMIT')
    finally:
        db.close()


def finish(task, status, error=None, root=ROOT):
    db=connection(root)
    db.execute('UPDATE tasks SET status=?,owner=NULL,updated=?,error=? WHERE id=?',
               (status,time.time(),error,task['id']))
    db.close()


def fail_owned_generation(owner, error, root=ROOT):
    db=connection(root)
    db.execute('UPDATE tasks SET status="failed_generation",owner=NULL,updated=?,error=? '
               'WHERE status="running" AND owner=?',(time.time(),error,owner))
    db.close()


def counts(root=ROOT):
    db=connection(root)
    result=dict(db.execute('SELECT status,count(*) FROM tasks GROUP BY status').fetchall())
    db.close();return result
