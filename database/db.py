"""SQLite persistence layer for AI Marketing A/B Testing Platform.

Uses parameterized queries across all 7 required tables and auto-detects
Hugging Face Spaces persistent `/data` storage.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_SETTINGS: dict[str, str] = {
    "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "significance_level": "0.05",
    "statistical_power": "0.80",
    "default_platform": "Meta Ads",
}


def resolve_storage_dir(explicit_dir: str | Path | None = None) -> tuple[Path, bool, str]:
    if explicit_dir is not None:
        path = Path(explicit_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path, False, f"Using configured storage directory: {path}"

    env_dir = os.getenv("STORAGE_DIR", "").strip()
    if env_dir:
        path = Path(env_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path, str(path).startswith("/data"), f"Using STORAGE_DIR path: {path}"

    hf_persistent = Path("/data")
    if hf_persistent.exists() and hf_persistent.is_dir() and os.access(hf_persistent, os.W_OK):
        app_dir = hf_persistent / "ai-marketing-ab-testing"
        app_dir.mkdir(parents=True, exist_ok=True)
        return app_dir, True, f"Hugging Face Persistent Storage detected at {app_dir}"

    local_dir = Path(__file__).resolve().parent.parent / "data"
    local_dir.mkdir(parents=True, exist_ok=True)
    return (
        local_dir,
        False,
        f"Using local directory ({local_dir}). Hugging Face Spaces without Persistent Storage resets container disk on restart.",
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class DatabaseManager:
    """Parameterized SQLite storage for A/B experiments, metrics, daily performance, and results."""

    def __init__(self, db_path: str | Path | None = None, storage_dir: str | Path | None = None) -> None:
        resolved_dir, is_persistent, storage_note = resolve_storage_dir(storage_dir)
        self.storage_dir = resolved_dir
        self.uploads_dir = self.storage_dir / "creative_uploads"
        self.exports_dir = self.storage_dir / "exports"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.is_persistent_storage = is_persistent
        self.storage_note = storage_note
        self.db_path = Path(db_path) if db_path is not None else (self.storage_dir / "ab_testing.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    experiment_type TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    target_audience TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    platform TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    is_sample INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiment_variants (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    variant_label TEXT NOT NULL CHECK (variant_label IN ('A', 'B')),
                    creative_text TEXT DEFAULT '',
                    image_path TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    UNIQUE (experiment_id, variant_label),
                    FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS campaign_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    variant_label TEXT NOT NULL CHECK (variant_label IN ('A', 'B')),
                    impressions INTEGER NOT NULL DEFAULT 0,
                    clicks INTEGER NOT NULL DEFAULT 0,
                    conversions INTEGER NOT NULL DEFAULT 0,
                    engagements INTEGER NOT NULL DEFAULT 0,
                    spend REAL NOT NULL DEFAULT 0.0,
                    revenue REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    UNIQUE (experiment_id, variant_label),
                    FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS daily_performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    variant_label TEXT NOT NULL CHECK (variant_label IN ('A', 'B')),
                    perf_date TEXT NOT NULL,
                    impressions INTEGER NOT NULL DEFAULT 0,
                    clicks INTEGER NOT NULL DEFAULT 0,
                    conversions INTEGER NOT NULL DEFAULT 0,
                    engagements INTEGER NOT NULL DEFAULT 0,
                    spend REAL NOT NULL DEFAULT 0.0,
                    revenue REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    UNIQUE (experiment_id, variant_label, perf_date),
                    FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS generated_marketing_copy (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER DEFAULT NULL,
                    copy_type TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    audience TEXT NOT NULL,
                    creative_a TEXT NOT NULL,
                    creative_b TEXT NOT NULL,
                    diff_summary TEXT DEFAULT '',
                    qualitative_feedback_json TEXT DEFAULT '{}',
                    model_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS experiment_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id INTEGER NOT NULL,
                    verdict TEXT NOT NULL,
                    ctr_diff REAL,
                    cvr_diff REAL,
                    ctr_p_value REAL,
                    cvr_p_value REAL,
                    summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS user_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            now = _utc_now()
            for k, v in DEFAULT_SETTINGS.items():
                conn.execute(
                    "INSERT OR IGNORE INTO user_settings (key, value, updated_at) VALUES (?, ?, ?)",
                    (k, v, now),
                )

    # ------------------------------------------------------------------
    # Experiments & Variants
    # ------------------------------------------------------------------
    def create_experiment(
        self,
        *,
        name: str,
        experiment_type: str,
        objective: str,
        target_audience: str,
        description: str,
        platform: str,
        start_date: str,
        end_date: str,
        creative_a_text: str = "",
        creative_b_text: str = "",
        creative_a_image: str = "",
        creative_b_image: str = "",
        status: str = "draft",
        is_sample: bool = False,
    ) -> int:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO experiments (
                    name, experiment_type, objective, target_audience, description,
                    platform, start_date, end_date, status, is_sample, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    experiment_type,
                    objective,
                    target_audience,
                    description,
                    platform,
                    start_date,
                    end_date,
                    status,
                    1 if is_sample else 0,
                    now,
                    now,
                ),
            )
            exp_id = int(cur.lastrowid)
            for label, txt, img in (("A", creative_a_text, creative_a_image), ("B", creative_b_text, creative_b_image)):
                conn.execute(
                    """
                    INSERT INTO experiment_variants (experiment_id, variant_label, creative_text, image_path, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (exp_id, label, txt, img, now),
                )
                conn.execute(
                    """
                    INSERT INTO campaign_metrics (
                        experiment_id, variant_label, impressions, clicks, conversions,
                        engagements, spend, revenue, updated_at
                    )
                    VALUES (?, ?, 0, 0, 0, 0, 0.0, 0.0, ?)
                    """,
                    (exp_id, label, now),
                )
            return exp_id

    def update_experiment(
        self,
        experiment_id: int,
        *,
        name: str,
        experiment_type: str,
        objective: str,
        target_audience: str,
        description: str,
        platform: str,
        start_date: str,
        end_date: str,
        creative_a_text: str,
        creative_b_text: str,
        creative_a_image: str | None = None,
        creative_b_image: str | None = None,
    ) -> bool:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE experiments
                SET name = ?, experiment_type = ?, objective = ?, target_audience = ?,
                    description = ?, platform = ?, start_date = ?, end_date = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    name,
                    experiment_type,
                    objective,
                    target_audience,
                    description,
                    platform,
                    start_date,
                    end_date,
                    now,
                    experiment_id,
                ),
            )
            if cur.rowcount == 0:
                return False
            conn.execute(
                "UPDATE experiment_variants SET creative_text = ? WHERE experiment_id = ? AND variant_label = 'A'",
                (creative_a_text, experiment_id),
            )
            conn.execute(
                "UPDATE experiment_variants SET creative_text = ? WHERE experiment_id = ? AND variant_label = 'B'",
                (creative_b_text, experiment_id),
            )
            if creative_a_image is not None:
                conn.execute(
                    "UPDATE experiment_variants SET image_path = ? WHERE experiment_id = ? AND variant_label = 'A'",
                    (creative_a_image, experiment_id),
                )
            if creative_b_image is not None:
                conn.execute(
                    "UPDATE experiment_variants SET image_path = ? WHERE experiment_id = ? AND variant_label = 'B'",
                    (creative_b_image, experiment_id),
                )
            return True

    def set_experiment_status(self, experiment_id: int, status: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE experiments SET status = ?, updated_at = ? WHERE id = ?",
                (status, _utc_now(), experiment_id),
            )
            return cur.rowcount > 0

    def delete_experiment(self, experiment_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
            return cur.rowcount > 0

    def get_experiment(self, experiment_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
            if not row:
                return None
            exp = dict(row)
            exp["is_sample"] = bool(exp.get("is_sample", 0))
            variants = conn.execute(
                "SELECT * FROM experiment_variants WHERE experiment_id = ? ORDER BY variant_label",
                (experiment_id,),
            ).fetchall()
            metrics = conn.execute(
                "SELECT * FROM campaign_metrics WHERE experiment_id = ? ORDER BY variant_label",
                (experiment_id,),
            ).fetchall()
            exp["variants"] = {v["variant_label"]: dict(v) for v in variants}
            exp["metrics"] = {m["variant_label"]: dict(m) for m in metrics}
            return exp

    def list_experiments(self, *, status: str = "All", search: str = "") -> list[dict[str, Any]]:
        query = "SELECT id FROM experiments WHERE 1=1"
        params: list[Any] = []
        if status and status != "All":
            query += " AND status = ?"
            params.append(status)
        if search.strip():
            like = f"%{search.strip()}%"
            query += " AND (name LIKE ? OR objective LIKE ? OR platform LIKE ? OR target_audience LIKE ?)"
            params.extend([like, like, like, like])
        query += " ORDER BY id DESC"
        with self._connect() as conn:
            ids = [r["id"] for r in conn.execute(query, params).fetchall()]
        return [exp for eid in ids if (exp := self.get_experiment(eid)) is not None]

    # ------------------------------------------------------------------
    # Metrics & Daily Performance
    # ------------------------------------------------------------------
    def upsert_campaign_metrics(
        self,
        *,
        experiment_id: int,
        variant_label: str,
        impressions: int,
        clicks: int,
        conversions: int,
        engagements: int,
        spend: float,
        revenue: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO campaign_metrics (
                    experiment_id, variant_label, impressions, clicks, conversions,
                    engagements, spend, revenue, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id, variant_label) DO UPDATE SET
                    impressions = excluded.impressions,
                    clicks = excluded.clicks,
                    conversions = excluded.conversions,
                    engagements = excluded.engagements,
                    spend = excluded.spend,
                    revenue = excluded.revenue,
                    updated_at = excluded.updated_at
                """,
                (
                    experiment_id,
                    variant_label,
                    int(impressions),
                    int(clicks),
                    int(conversions),
                    int(engagements),
                    float(spend),
                    float(revenue),
                    _utc_now(),
                ),
            )

    def upsert_daily_performance(
        self,
        *,
        experiment_id: int,
        variant_label: str,
        perf_date: str,
        impressions: int,
        clicks: int,
        conversions: int,
        engagements: int,
        spend: float,
        revenue: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_performance (
                    experiment_id, variant_label, perf_date, impressions, clicks,
                    conversions, engagements, spend, revenue, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id, variant_label, perf_date) DO UPDATE SET
                    impressions = excluded.impressions,
                    clicks = excluded.clicks,
                    conversions = excluded.conversions,
                    engagements = excluded.engagements,
                    spend = excluded.spend,
                    revenue = excluded.revenue
                """,
                (
                    experiment_id,
                    variant_label,
                    perf_date,
                    int(impressions),
                    int(clicks),
                    int(conversions),
                    int(engagements),
                    float(spend),
                    float(revenue),
                    _utc_now(),
                ),
            )

    def sync_campaign_totals_from_daily(self, experiment_id: int) -> None:
        """Re-aggregate daily_performance rows into campaign_metrics when daily data exists."""
        with self._connect() as conn:
            for label in ("A", "B"):
                row = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(impressions), 0) AS imp,
                        COALESCE(SUM(clicks), 0) AS clk,
                        COALESCE(SUM(conversions), 0) AS conv,
                        COALESCE(SUM(engagements), 0) AS eng,
                        COALESCE(SUM(spend), 0.0) AS sp,
                        COALESCE(SUM(revenue), 0.0) AS rev,
                        COUNT(*) AS cnt
                    FROM daily_performance
                    WHERE experiment_id = ? AND variant_label = ?
                    """,
                    (experiment_id, label),
                ).fetchone()
                if row and row["cnt"] > 0:
                    conn.execute(
                        """
                        UPDATE campaign_metrics
                        SET impressions = ?, clicks = ?, conversions = ?, engagements = ?,
                            spend = ?, revenue = ?, updated_at = ?
                        WHERE experiment_id = ? AND variant_label = ?
                        """,
                        (
                            int(row["imp"]),
                            int(row["clk"]),
                            int(row["conv"]),
                            int(row["eng"]),
                            float(row["sp"]),
                            float(row["rev"]),
                            _utc_now(),
                            experiment_id,
                            label,
                        ),
                    )

    def get_daily_performance(self, experiment_id: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if experiment_id is not None:
                rows = conn.execute(
                    "SELECT * FROM daily_performance WHERE experiment_id = ? ORDER BY perf_date ASC, variant_label ASC",
                    (experiment_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM daily_performance ORDER BY perf_date ASC, experiment_id ASC, variant_label ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Generated Copy, Saved Results, Settings
    # ------------------------------------------------------------------
    def save_generated_copy(
        self,
        *,
        copy_type: str,
        platform: str,
        audience: str,
        creative_a: str,
        creative_b: str,
        diff_summary: str,
        qualitative_feedback: dict[str, Any],
        model_name: str,
        experiment_id: int | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO generated_marketing_copy (
                    experiment_id, copy_type, platform, audience, creative_a, creative_b,
                    diff_summary, qualitative_feedback_json, model_name, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    copy_type,
                    platform,
                    audience,
                    creative_a,
                    creative_b,
                    diff_summary,
                    json.dumps(qualitative_feedback),
                    model_name,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_generated_copy(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM generated_marketing_copy ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["qualitative_feedback"] = json.loads(d.get("qualitative_feedback_json") or "{}")
                out.append(d)
            return out

    def save_experiment_result(
        self,
        *,
        experiment_id: int,
        verdict: str,
        ctr_diff: float | None,
        cvr_diff: float | None,
        ctr_p_value: float | None,
        cvr_p_value: float | None,
        summary: dict[str, Any],
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO experiment_results (
                    experiment_id, verdict, ctr_diff, cvr_diff, ctr_p_value, cvr_p_value, summary_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    verdict,
                    ctr_diff,
                    cvr_diff,
                    ctr_p_value,
                    cvr_p_value,
                    json.dumps(summary),
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_experiment_results(self, experiment_id: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if experiment_id is not None:
                rows = conn.execute(
                    "SELECT * FROM experiment_results WHERE experiment_id = ? ORDER BY id DESC",
                    (experiment_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM experiment_results ORDER BY id DESC LIMIT 50").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["summary"] = json.loads(d.get("summary_json") or "{}")
                out.append(d)
            return out

    def get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM user_settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def get_all_settings(self) -> dict[str, str]:
        settings = dict(DEFAULT_SETTINGS)
        with self._connect() as conn:
            for r in conn.execute("SELECT key, value FROM user_settings").fetchall():
                settings[r["key"]] = r["value"]
        return settings

    def update_settings(self, updates: dict[str, Any]) -> dict[str, str]:
        now = _utc_now()
        with self._connect() as conn:
            for k, v in updates.items():
                conn.execute(
                    """
                    INSERT INTO user_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (k, str(v), now),
                )
        return self.get_all_settings()
