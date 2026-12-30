"""SQLite connection and schema management."""
import hashlib
import sqlite3
from contextlib import contextmanager
from agent_harness.config import DATABASE_FILE

V8_MIGRATION_ID = "v8_coordinated_invention_batches"
V82_MIGRATION_ID = "v8_2_autonomous_specification_design"
V8_REQUIRED_TABLES = frozenset({
    "invention_batches",
    "invention_proposals",
    "invention_dependencies",
    "invention_integration_reports",
})
V82_REQUIRED_TABLES = frozenset({
    "specification_designs",
    "trusted_oracles",
})

TASK_STATUSES = frozenset({
    "running",
    "completed",
    "failed",
    "cancelled",
    "blocked",
    "needs_clarification",
    "awaiting_approval",
})

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS tasks (
        task_id TEXT PRIMARY KEY,
        description TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS executions (
        execution_id TEXT PRIMARY KEY,
        task_id TEXT,
        tool_name TEXT NOT NULL,
        success INTEGER NOT NULL,
        error_type TEXT,
        output TEXT,
        duration_ms REAL NOT NULL,
        timestamp TEXT NOT NULL,
        FOREIGN KEY (task_id) REFERENCES tasks(task_id)
    )""",
    """CREATE TABLE IF NOT EXISTS task_checkpoints (
        checkpoint_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        state TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (task_id) REFERENCES tasks(task_id)
    )""",
    """CREATE TABLE IF NOT EXISTS plans (
        plan_id TEXT PRIMARY KEY,
        task_id TEXT,
        objective TEXT NOT NULL,
        status TEXT NOT NULL,
        plan_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS autonomous_plans (
        plan_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        objective TEXT NOT NULL,
        decision TEXT NOT NULL,
        status TEXT NOT NULL,
        plan_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (task_id) REFERENCES tasks(task_id)
    )""",
    """CREATE TABLE IF NOT EXISTS execution_traces (
        trace_id TEXT PRIMARY KEY,
        plan_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        event_type TEXT NOT NULL,
        details_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (plan_id) REFERENCES autonomous_plans(plan_id),
        FOREIGN KEY (task_id) REFERENCES tasks(task_id)
    )""",
    """CREATE TABLE IF NOT EXISTS schema_migrations (
        migration_id TEXT PRIMARY KEY,
        applied_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS invention_batches (
        batch_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        plan_id TEXT NOT NULL,
        objective TEXT NOT NULL,
        status TEXT NOT NULL,
        integration_status TEXT,
        integration_result TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (task_id) REFERENCES tasks(task_id),
        FOREIGN KEY (plan_id) REFERENCES autonomous_plans(plan_id)
    )""",
    """CREATE TABLE IF NOT EXISTS invention_proposals (
        proposal_id TEXT PRIMARY KEY,
        batch_id TEXT NOT NULL,
        requirement TEXT NOT NULL,
        tool_name TEXT NOT NULL,
        invention_id TEXT NOT NULL UNIQUE,
        version INTEGER,
        status TEXT NOT NULL,
        specification TEXT,
        validation_result TEXT,
        artifact_sha256 TEXT,
        error TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(batch_id, requirement),
        FOREIGN KEY (batch_id) REFERENCES invention_batches(batch_id)
    )""",
    """CREATE TABLE IF NOT EXISTS invention_dependencies (
        proposal_id TEXT NOT NULL,
        dependency_kind TEXT NOT NULL
            CHECK (dependency_kind IN ('proposal', 'capability')),
        dependency_ref TEXT NOT NULL,
        position INTEGER NOT NULL,
        PRIMARY KEY (proposal_id, dependency_kind, dependency_ref),
        FOREIGN KEY (proposal_id) REFERENCES invention_proposals(proposal_id)
    )""",
    """CREATE TABLE IF NOT EXISTS specification_designs (
        specification_id TEXT PRIMARY KEY,
        proposal_id TEXT NOT NULL,
        invention_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        specification_json TEXT NOT NULL,
        specification_sha256 TEXT NOT NULL,
        provenance_json TEXT NOT NULL,
        validation_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE (proposal_id, version),
        FOREIGN KEY (proposal_id) REFERENCES invention_proposals(proposal_id)
    )""",
    """CREATE TABLE IF NOT EXISTS trusted_oracles (
        oracle_record_id TEXT PRIMARY KEY,
        specification_id TEXT NOT NULL UNIQUE,
        proposal_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        oracle_source TEXT NOT NULL,
        oracle_sha256 TEXT NOT NULL,
        provenance_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE (proposal_id, version),
        FOREIGN KEY (specification_id)
            REFERENCES specification_designs(specification_id),
        FOREIGN KEY (proposal_id) REFERENCES invention_proposals(proposal_id)
    )""",
    """CREATE TABLE IF NOT EXISTS invention_integration_reports (
        integration_id TEXT PRIMARY KEY,
        batch_id TEXT NOT NULL,
        status TEXT NOT NULL,
        oracle_id TEXT NOT NULL,
        oracle_sha256 TEXT NOT NULL,
        source_hashes TEXT NOT NULL,
        report TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (batch_id) REFERENCES invention_batches(batch_id)
    )""",
    """CREATE TABLE IF NOT EXISTS capabilities (
        capability_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL,
        category TEXT NOT NULL,
        implementation TEXT,
        version INTEGER NOT NULL DEFAULT 1,
        validation_status TEXT NOT NULL,
        state TEXT NOT NULL,
        permissions TEXT NOT NULL,
        metrics TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS capability_versions (
        capability_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        implementation TEXT NOT NULL,
        state TEXT NOT NULL,
        metrics TEXT NOT NULL,
        validation_report TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY (capability_id, version)
    )""",
    """CREATE TABLE IF NOT EXISTS inventions (
        invention_id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        rationale TEXT NOT NULL,
        specification TEXT NOT NULL,
        implementation TEXT,
        tests TEXT,
        state TEXT NOT NULL,
        version INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS invention_versions (
        invention_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        rationale TEXT NOT NULL,
        specification TEXT NOT NULL,
        implementation TEXT NOT NULL,
        tests TEXT NOT NULL,
        state TEXT NOT NULL,
        artifact_sha256 TEXT NOT NULL,
        parent_version INTEGER,
        improvement_reason TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (invention_id, version),
        FOREIGN KEY (invention_id) REFERENCES inventions(invention_id)
    )""",
    """CREATE TABLE IF NOT EXISTS validation_reports (
        report_id TEXT PRIMARY KEY,
        invention_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        requirements TEXT NOT NULL,
        test_results TEXT NOT NULL,
        security_results TEXT NOT NULL,
        performance TEXT NOT NULL,
        overall_assessment TEXT NOT NULL,
        source_sha256 TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        FOREIGN KEY (invention_id) REFERENCES inventions(invention_id)
    )""",
    """CREATE TABLE IF NOT EXISTS approval_decisions (
        decision_id TEXT PRIMARY KEY,
        invention_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        decision TEXT NOT NULL,
        reason TEXT,
        approver TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (invention_id) REFERENCES inventions(invention_id)
    )""",
    """CREATE TABLE IF NOT EXISTS strategies (
        strategy_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL,
        applicable_problem_types TEXT NOT NULL,
        prerequisites TEXT NOT NULL,
        required_capabilities TEXT NOT NULL,
        steps TEXT NOT NULL,
        failure_conditions TEXT NOT NULL,
        version INTEGER NOT NULL DEFAULT 1,
        state TEXT NOT NULL,
        evaluation_history TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS experiences (
        experience_id TEXT PRIMARY KEY,
        task_id TEXT,
        objective TEXT NOT NULL,
        classification TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS observations (
        observation_id TEXT PRIMARY KEY,
        task_id TEXT,
        event_type TEXT NOT NULL,
        data TEXT NOT NULL,
        duration_ms REAL,
        created_at TEXT NOT NULL
    )""",
)

@contextmanager
def get_connection():
    connection = sqlite3.connect(DATABASE_FILE)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

def initialize_database() -> None:
    with get_connection() as connection:
        for statement in SCHEMA:
            connection.execute(statement)
        connection.execute(
            """INSERT OR IGNORE INTO schema_migrations (migration_id, applied_at)
               VALUES (?, datetime('now'))""",
            (V8_MIGRATION_ID,),
        )
        connection.execute(
            """INSERT OR IGNORE INTO schema_migrations (migration_id, applied_at)
               VALUES (?, datetime('now'))""",
            (V82_MIGRATION_ID,),
        )
        report_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(validation_reports)")
        }
        if "source_sha256" not in report_columns:
            connection.execute(
                "ALTER TABLE validation_reports "
                "ADD COLUMN source_sha256 TEXT NOT NULL DEFAULT ''"
            )
        legacy_inventions = connection.execute(
            """SELECT invention_id, kind, name, rationale, specification,
                      implementation, tests, state, version, created_at, updated_at
               FROM inventions"""
        ).fetchall()
        for row in legacy_inventions:
            (
                invention_id, kind, name, rationale, specification,
                implementation, tests, state, version, created_at, updated_at,
            ) = row
            source = implementation or ""
            artifact_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
            connection.execute(
                """INSERT OR IGNORE INTO invention_versions
                   (invention_id, version, kind, name, rationale, specification,
                    implementation, tests, state, artifact_sha256, parent_version,
                    improvement_reason, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)""",
                (
                    invention_id, version, kind, name, rationale, specification,
                    source, tests or "", state, artifact_sha256, created_at, updated_at,
                ),
            )
            connection.execute(
                """UPDATE validation_reports
                   SET source_sha256 = ?
                   WHERE invention_id = ? AND version = ? AND source_sha256 = ''""",
                (artifact_sha256, invention_id, version),
            )
        connection.execute(
            """CREATE UNIQUE INDEX IF NOT EXISTS one_active_invention_version
               ON invention_versions(invention_id) WHERE state = 'active'"""
        )
        connection.execute(
            """UPDATE approval_decisions
               SET decision = 'pending'
               WHERE decision = 'modification_requested'
                 AND reason = 'Awaiting human review'
                 AND approver = 'human'
                 AND EXISTS (
                     SELECT 1 FROM inventions i
                     JOIN validation_reports r
                       ON r.invention_id = i.invention_id
                      AND r.version = i.version
                     WHERE i.invention_id = approval_decisions.invention_id
                       AND i.version = approval_decisions.version
                       AND i.state = 'awaiting_approval'
                       AND r.overall_assessment = 'passed'
                       AND r.rowid = (
                           SELECT latest_report.rowid FROM validation_reports latest_report
                           WHERE latest_report.invention_id = i.invention_id
                             AND latest_report.version = i.version
                           ORDER BY latest_report.created_at DESC,
                                    latest_report.rowid DESC
                           LIMIT 1
                       )
                 )"""
        )


def verify_v8_schema() -> str:
    """Fail startup if the configured database is not migrated to V8."""
    with get_connection() as connection:
        migrations = {
            row[0] for row in connection.execute(
                "SELECT migration_id FROM schema_migrations"
            )
        }
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    missing = V8_REQUIRED_TABLES - tables
    if V8_MIGRATION_ID not in migrations or missing:
        raise RuntimeError(
            "The configured database is not initialized for V8; "
            f"missing migration or tables: {sorted(missing)}"
        )
    return V8_MIGRATION_ID


def verify_v82_schema() -> str:
    """Fail startup or a workflow when V8.2 design persistence is unavailable."""
    with get_connection() as connection:
        migrations = {
            row[0] for row in connection.execute(
                "SELECT migration_id FROM schema_migrations"
            )
        }
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    missing = V82_REQUIRED_TABLES - tables
    if V82_MIGRATION_ID not in migrations or missing:
        raise RuntimeError(
            "The configured database is not initialized for V8.2; "
            f"missing migration or tables: {sorted(missing)}"
        )
    return V82_MIGRATION_ID
