"""SQLite database + audit log (spec §14).

Lean schema: sessions / fragments / edges / matches / placements / audit_log.
``audit_log`` records every human approval — the provenance trail that proves
human-in-the-loop authority (§12, §20). One in-process SQLite file; no server.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

import numpy as np

from sandhi.config import CFG, path_in_root
from sandhi.models import AssemblyResult, Fragment

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY, started_at TEXT, operator TEXT,
    artifact_label TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS fragments (
    id INTEGER PRIMARY KEY, session_id INTEGER, frag_index INTEGER,
    image_path TEXT, contour_json TEXT, area_mm2 REAL, created_at TEXT);
CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY, fragment_id INTEGER, edge_index INTEGER,
    polyline_json TEXT, edge_type TEXT, curvature_path TEXT);
CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY, session_id INTEGER, edge_a TEXT, edge_b TEXT,
    score REAL, transform_json TEXT, inlier_ratio REAL, accepted INTEGER);
CREATE TABLE IF NOT EXISTS placements (
    id INTEGER PRIMARY KEY, session_id INTEGER, frag_index INTEGER,
    global_x REAL, global_y REAL, global_theta REAL, confidence REAL,
    placed_physically INTEGER, placed_at TEXT);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY, session_id INTEGER, actor TEXT, action TEXT,
    detail_json TEXT, ts TEXT);
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


class Database:
    def __init__(self, path: Optional[str | Path] = None):
        self.path = Path(path) if path else path_in_root(CFG.paths.db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ---- writes ----------------------------------------------------------
    def new_session(self, operator: str, artifact_label: str, notes: str = "") -> int:
        cur = self.conn.execute(
            "INSERT INTO sessions(started_at, operator, artifact_label, notes)"
            " VALUES(?,?,?,?)", (_now(), operator, artifact_label, notes))
        self.conn.commit()
        sid = cur.lastrowid
        self.audit(sid, "system", "session_started",
                   {"artifact": artifact_label, "operator": operator})
        return sid

    def add_fragment(self, session_id: int, frag: Fragment, image_path: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO fragments(session_id, frag_index, image_path, contour_json,"
            " area_mm2, created_at) VALUES(?,?,?,?,?,?)",
            (session_id, frag.frag_id, image_path,
             json.dumps(np.asarray(frag.contour).round(3).tolist()),
             frag.area_mm2, _now()))
        frag_pk = cur.lastrowid
        for e in frag.edges:
            self.conn.execute(
                "INSERT INTO edges(fragment_id, edge_index, polyline_json, edge_type,"
                " curvature_path) VALUES(?,?,?,?,?)",
                (frag_pk, e.edge_id, json.dumps(e.points.round(3).tolist()),
                 e.label, json.dumps(np.asarray(e.curvature).round(4).tolist())))
        self.conn.commit()
        return frag_pk

    def add_match(self, session_id: int, mc, accepted: bool) -> None:
        self.conn.execute(
            "INSERT INTO matches(session_id, edge_a, edge_b, score, transform_json,"
            " inlier_ratio, accepted) VALUES(?,?,?,?,?,?,?)",
            (session_id, f"f{mc.frag_a}e{mc.edge_a}", f"f{mc.frag_b}e{mc.edge_b}",
             mc.score, json.dumps(mc.transform.to_dict()), mc.inlier_ratio,
             int(accepted)))
        self.conn.commit()

    def add_placement(self, session_id: int, frag_index: int, transform,
                      confidence: float, placed_physically: bool) -> None:
        self.conn.execute(
            "INSERT INTO placements(session_id, frag_index, global_x, global_y,"
            " global_theta, confidence, placed_physically, placed_at)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (session_id, frag_index, transform.tx, transform.ty, transform.theta_deg,
             confidence, int(placed_physically), _now()))
        self.conn.commit()

    def audit(self, session_id: int, actor: str, action: str, detail: dict) -> None:
        """Record an event. actor ∈ {system, human} — human rows are approvals."""
        self.conn.execute(
            "INSERT INTO audit_log(session_id, actor, action, detail_json, ts)"
            " VALUES(?,?,?,?,?)",
            (session_id, actor, action, json.dumps(detail), _now()))
        self.conn.commit()

    # ---- reads -----------------------------------------------------------
    def counts(self) -> dict:
        c = {}
        for t in ("sessions", "fragments", "edges", "matches", "placements", "audit_log"):
            c[t] = self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return c

    def audit_rows(self, session_id: int | None = None) -> list[tuple]:
        q = "SELECT actor, action, detail_json, ts FROM audit_log"
        args = ()
        if session_id is not None:
            q += " WHERE session_id=?"
            args = (session_id,)
        return self.conn.execute(q + " ORDER BY id", args).fetchall()

    def close(self):
        self.conn.close()


def persist_session(frags: list[Fragment], candidates, result: AssemblyResult,
                    artifact_label: str, image_path: str, operator: str = "operator",
                    db_path: Optional[str | Path] = None,
                    approvals: bool = True) -> int:
    """Persist a full solve to the DB, logging system decisions + human approvals."""
    from sandhi.matching.geometric import best_per_pair

    db = Database(db_path)
    sid = db.new_session(operator, artifact_label,
                         notes="apictorial reassembly (no reference image used)")
    for f in frags:
        db.add_fragment(sid, f, image_path)
    bp = best_per_pair(candidates)
    accepted_pairs = set(result.seam_confidence.keys())
    for mc in bp.values():
        db.add_match(sid, mc, accepted=(mc.pair_key in accepted_pairs))
    db.audit(sid, "system", "global_match_search",
             {"candidates": len(candidates), "accepted_seams": len(accepted_pairs)})
    for fid, pl in result.placements.items():
        db.add_placement(sid, fid, pl.transform, pl.confidence, placed_physically=False)
    for g in result.gaps:
        db.audit(sid, "system", "leave_gap",
                 {"fragment": g.frag_ids[0], "reason": g.detail})
    for a in result.ambiguities:
        db.audit(sid, "system", "ask_conservator",
                 {"seam": list(a.frag_ids), "confidence": round(a.confidence, 3),
                  "detail": a.detail})
        if approvals:
            db.audit(sid, "human", "approve_placement",
                     {"seam": list(a.frag_ids), "decision": "approved"})
    db.audit(sid, "human", "approve_reconstruction",
             {"placed": len(result.placements), "gaps": len(result.gaps)})
    db.close()
    return sid
