"""Append-only, SHA-256 hash-chained audit trail."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_json(payload: Any) -> str:
    """Serialize payload deterministically for hashing and logging."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def compute_entry_hash(
    seq: int,
    day: int,
    client_id: str,
    event_type: str,
    payload_json: str,
    prev_hash: str,
) -> str:
    """Compute SHA-256 hash chaining an audit entry to the previous entry."""
    preimage = f"{seq}|{day}|{client_id}|{event_type}|{payload_json}|{prev_hash}"
    return hashlib.sha256(preimage.encode("utf-8")).hexdigest()


def append_audit_in_tx(
    conn: sqlite3.Connection,
    day: int,
    client_id: str,
    event_type: str,
    payload: dict[str, Any],
) -> tuple[int, str]:
    """Append an audit entry inside an active SQLite transaction."""
    row = conn.execute(
        "SELECT seq, entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1"
    ).fetchone()
    if row is None:
        next_seq = 1
        prev_hash = GENESIS_HASH
    else:
        next_seq = int(row[0]) + 1
        prev_hash = str(row[1])

    payload_json = canonical_json(payload)
    entry_hash = compute_entry_hash(
        seq=next_seq,
        day=day,
        client_id=client_id,
        event_type=event_type,
        payload_json=payload_json,
        prev_hash=prev_hash,
    )
    conn.execute(
        """
        INSERT INTO audit_log (seq, event_type, client_id, day, payload_json, prev_hash, entry_hash)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (next_seq, event_type, client_id, day, payload_json, prev_hash, entry_hash),
    )
    return next_seq, entry_hash


def export_audit_jsonl(conn: sqlite3.Connection, path: Path) -> int:
    """Export the full hash-chained audit_log table to JSONL atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = conn.execute(
        """
        SELECT seq, event_type, client_id, day, payload_json, prev_hash, entry_hash
        FROM audit_log
        ORDER BY seq ASC
        """
    ).fetchall()
    tmp_path = path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for seq, event_type, client_id, day, payload_json, prev_hash, entry_hash in rows:
            record = {
                "seq": seq,
                "event_type": event_type,
                "client_id": client_id,
                "day": day,
                "payload": json.loads(payload_json),
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
            }
            fh.write(canonical_json(record) + "\n")
    tmp_path.replace(path)
    return len(rows)


def verify_db_audit_chain(conn: sqlite3.Connection) -> tuple[bool, str]:
    """Verify hash-chain integrity across all rows in the SQLite audit_log."""
    rows = conn.execute(
        """
        SELECT seq, event_type, client_id, day, payload_json, prev_hash, entry_hash
        FROM audit_log
        ORDER BY seq ASC
        """
    ).fetchall()
    expected_prev = GENESIS_HASH
    for idx, (seq, event_type, client_id, day, payload_json, prev_hash, entry_hash) in enumerate(
        rows, start=1
    ):
        if seq != idx:
            return False, f"Sequence gap at index {idx}: got seq={seq}"
        if prev_hash != expected_prev:
            return False, f"Broken prev_hash at seq={seq}"
        recomputed = compute_entry_hash(
            seq=seq,
            day=day,
            client_id=client_id,
            event_type=event_type,
            payload_json=payload_json,
            prev_hash=prev_hash,
        )
        if entry_hash != recomputed:
            return False, f"Hash mismatch at seq={seq}"
        expected_prev = entry_hash
    return True, f"Verified {len(rows)} audit entries"


def verify_jsonl_audit_chain(path: Path) -> tuple[bool, str]:
    """Verify hash-chain integrity of an exported audit_log.jsonl file."""
    if not path.exists():
        return False, f"Audit log file not found: {path}"
    expected_prev = GENESIS_HASH
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            seq = record["seq"]
            if seq != idx:
                return False, f"Sequence gap at line {idx}: got seq={seq}"
            if record["prev_hash"] != expected_prev:
                return False, f"Broken prev_hash at seq={seq}"
            payload_json = canonical_json(record["payload"])
            recomputed = compute_entry_hash(
                seq=seq,
                day=record["day"],
                client_id=record["client_id"],
                event_type=record["event_type"],
                payload_json=payload_json,
                prev_hash=record["prev_hash"],
            )
            if record["entry_hash"] != recomputed:
                return False, f"Hash mismatch at seq={seq}"
            expected_prev = record["entry_hash"]
            count += 1
    return True, f"Verified {count} JSONL audit entries"
