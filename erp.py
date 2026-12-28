from __future__ import annotations

from collections import deque
import hashlib
from pathlib import Path
import random
import sqlite3
import threading
import time
from datetime import datetime, timedelta

import pandas as pd

DEFAULT_DB_PATH = "erp_inventory.db"
DEFAULT_CATALOG_PATH = "archive/shop-product-catalog.csv"
STORES = ("BLR-01", "BLR-02", "BLR-03")
LOW_STOCK_THRESHOLD = 5
MANUAL_OVERRIDE_COOLDOWN_SECONDS = 60.0

PROMO_CATALOG = (
    "",
    "15% Seasonal Footwear Bundle",
    "10% Loyalty Member Perk",
    "Flash 10% Off Today",
)

_DB_LOCK = threading.RLock()


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _connect(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS inventory (
            product_id TEXT NOT NULL,
            store_id TEXT NOT NULL,
            product_name TEXT NOT NULL,
            brand TEXT NOT NULL,
            category_color TEXT NOT NULL,
            floor_stock INTEGER NOT NULL,
            backroom_stock INTEGER NOT NULL,
            aisle_bin TEXT NOT NULL,
            low_stock_threshold INTEGER NOT NULL DEFAULT 5,
            live_price REAL NOT NULL,
            active_promo TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (product_id, store_id)
        );

        CREATE TABLE IF NOT EXISTS erp_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            store_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            product_name TEXT NOT NULL,
            event_type TEXT NOT NULL,
            delta INTEGER NOT NULL,
            floor_after INTEGER NOT NULL,
            backroom_after INTEGER NOT NULL,
            note TEXT NOT NULL DEFAULT ''
        );

        CREATE INDEX IF NOT EXISTS idx_erp_events_store_id
            ON erp_events (store_id, event_id DESC);
        """
    )


def _deterministic_seed_values(
    product_id: str, store_id: str, base_price: float
) -> dict[str, object]:
    digest = hashlib.sha256(f"{product_id}:{store_id}".encode("utf-8")).digest()
    blr1_bucket = hashlib.sha256(f"{product_id}:BLR-01".encode("utf-8")).digest()[0] % 100
    bucket = digest[0] % 100

    if store_id == "BLR-01":
        if bucket < 12:
            floor_stock, backroom_stock = 0, 0
        elif bucket < 24:
            floor_stock = 1 + (digest[1] % 3)
            backroom_stock = digest[2] % 3  # 1..5 total -> low stock
        else:
            floor_stock = 4 + (digest[1] % 12)
            backroom_stock = 6 + (digest[2] % 20)
    else:
        if blr1_bucket < 12:
            # Guarantee nearby branch stock whenever BLR-01 starts out of stock.
            floor_stock = 3 + (digest[1] % 8)
            backroom_stock = 4 + (digest[2] % 12)
        elif bucket < 8:
            floor_stock, backroom_stock = 0, 0
        elif bucket < 18:
            floor_stock = 1 + (digest[1] % 3)
            backroom_stock = digest[2] % 3
        else:
            floor_stock = 4 + (digest[1] % 12)
            backroom_stock = 5 + (digest[2] % 18)

    aisle = 1 + (digest[3] % 8)
    bay = chr(65 + (digest[4] % 4))
    bin_num = 1 + (digest[5] % 12)
    aisle_bin = f"Aisle {aisle} / Bay {bay} / Bin {bin_num:02d}"

    promo = PROMO_CATALOG[1 + (digest[6] % (len(PROMO_CATALOG) - 1))] if (digest[7] % 100) < 15 else ""
    return {
        "floor_stock": int(floor_stock),
        "backroom_stock": int(backroom_stock),
        "aisle_bin": aisle_bin,
        "live_price": float(base_price),
        "active_promo": promo,
    }


def ensure_erp_db(
    db_path: str = DEFAULT_DB_PATH,
    catalog_path: str = DEFAULT_CATALOG_PATH,
) -> None:
    """Create SQLite WAL schema and seed all catalog SKUs deterministically if empty."""
    with _DB_LOCK:
        db_file = Path(db_path)
        if db_file.parent and str(db_file.parent) != ".":
            db_file.parent.mkdir(parents=True, exist_ok=True)

        conn = _connect(db_path)
        try:
            _init_schema(conn)
            count = conn.execute("SELECT COUNT(*) FROM inventory").fetchone()[0]
            if count > 0:
                conn.commit()
                return

            catalog = Path(catalog_path)
            if not catalog.is_file():
                raise FileNotFoundError(
                    f"Cannot seed ERP database: catalog not found at '{catalog_path}'."
                )

            df = pd.read_csv(catalog).fillna("")
            now = _now_iso()
            rows_to_insert = []
            for _, row in df.iterrows():
                pid = str(row["ProductID"]).strip()
                name = str(row["ProductName"]).strip()
                brand = str(row["ProductBrand"]).strip()
                color = str(row["PrimaryColor"]).strip()
                try:
                    price = float(row["Price"]) if row["Price"] != "" else 0.0
                except (TypeError, ValueError):
                    price = 0.0

                for store_id in STORES:
                    seeded = _deterministic_seed_values(pid, store_id, price)
                    rows_to_insert.append(
                        (
                            pid,
                            store_id,
                            name,
                            brand,
                            color,
                            seeded["floor_stock"],
                            seeded["backroom_stock"],
                            seeded["aisle_bin"],
                            LOW_STOCK_THRESHOLD,
                            seeded["live_price"],
                            seeded["active_promo"],
                            now,
                        )
                    )

            conn.executemany(
                """
                INSERT INTO inventory (
                    product_id, store_id, product_name, brand, category_color,
                    floor_stock, backroom_stock, aisle_bin, low_stock_threshold,
                    live_price, active_promo, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            conn.commit()
        finally:
            conn.close()


def _format_inventory_row(
    row: sqlite3.Row, nearby_branches: dict[str, int]
) -> dict[str, object]:
    floor_stock = int(row["floor_stock"])
    backroom_stock = int(row["backroom_stock"])
    total_stock = floor_stock + backroom_stock
    threshold = int(row["low_stock_threshold"])
    out_of_stock = total_stock <= 0
    low_stock = 0 < total_stock <= threshold
    if out_of_stock:
        status = "OUT OF STOCK"
    elif low_stock:
        status = "LOW STOCK"
    else:
        status = "IN STOCK"

    return {
        "product_id": row["product_id"],
        "store_id": row["store_id"],
        "product_name": row["product_name"],
        "brand": row["brand"],
        "category_color": row["category_color"],
        "floor_stock": floor_stock,
        "backroom_stock": backroom_stock,
        "total_stock": total_stock,
        "aisle_bin": row["aisle_bin"],
        "low_stock_threshold": threshold,
        "live_price": float(row["live_price"]),
        "active_promo": row["active_promo"],
        "low_stock": low_stock,
        "out_of_stock": out_of_stock,
        "status": status,
        "updated_at": row["updated_at"],
        "nearby_branches": nearby_branches,
    }


def get_live_inventory(
    product_ids: list[str],
    store_id: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, dict[str, object]]:
    """Fetch live inventory for product_ids at store_id plus nearby branch totals."""
    clean_ids = [str(pid).strip() for pid in product_ids if str(pid).strip()]
    if not clean_ids:
        return {}

    ensure_erp_db(db_path)
    placeholders = ",".join("?" for _ in clean_ids)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                f"""
                SELECT * FROM inventory
                WHERE product_id IN ({placeholders})
                """,
                clean_ids,
            ).fetchall()
        finally:
            conn.close()

    by_pid_store: dict[str, dict[str, sqlite3.Row]] = {}
    for row in rows:
        by_pid_store.setdefault(row["product_id"], {})[row["store_id"]] = row

    result: dict[str, dict[str, object]] = {}
    for pid in clean_ids:
        store_map = by_pid_store.get(pid)
        if not store_map or store_id not in store_map:
            continue
        nearby = {
            branch: int(branch_row["floor_stock"]) + int(branch_row["backroom_stock"])
            for branch, branch_row in sorted(store_map.items())
            if branch != store_id
        }
        result[pid] = _format_inventory_row(store_map[store_id], nearby)
    return result


def get_recent_events(
    store_id: str | None = None,
    limit: int = 30,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    """Return the latest ERP transactions ordered newest-first."""
    ensure_erp_db(db_path)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            if store_id:
                rows = conn.execute(
                    """
                    SELECT * FROM erp_events
                    WHERE store_id = ?
                    ORDER BY event_id DESC
                    LIMIT ?
                    """,
                    (store_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM erp_events
                    ORDER BY event_id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        finally:
            conn.close()
    return [dict(row) for row in rows]


def get_store_kpis(
    store_id: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Compute live stock KPIs and recent event velocity for store_id."""
    ensure_erp_db(db_path)
    cutoff = (datetime.now().astimezone() - timedelta(seconds=60)).isoformat(
        timespec="seconds"
    )
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_skus,
                    SUM(CASE WHEN (floor_stock + backroom_stock) > low_stock_threshold THEN 1 ELSE 0 END) AS in_stock_count,
                    SUM(CASE WHEN (floor_stock + backroom_stock) > 0 AND (floor_stock + backroom_stock) <= low_stock_threshold THEN 1 ELSE 0 END) AS low_stock_count,
                    SUM(CASE WHEN (floor_stock + backroom_stock) <= 0 THEN 1 ELSE 0 END) AS out_of_stock_count
                FROM inventory
                WHERE store_id = ?
                """,
                (store_id,),
            ).fetchone()
            recent_rows = conn.execute(
                """
                SELECT timestamp FROM erp_events
                WHERE store_id = ?
                ORDER BY event_id DESC
                LIMIT 200
                """,
                (store_id,),
            ).fetchall()
        finally:
            conn.close()

    cutoff_dt = datetime.fromisoformat(cutoff)
    events_last_60s = 0
    for row in recent_rows:
        try:
            if datetime.fromisoformat(row["timestamp"]) >= cutoff_dt:
                events_last_60s += 1
        except ValueError:
            continue

    return {
        "total_skus": int(agg["total_skus"] or 0),
        "in_stock_count": int(agg["in_stock_count"] or 0),
        "low_stock_count": int(agg["low_stock_count"] or 0),
        "out_of_stock_count": int(agg["out_of_stock_count"] or 0),
        "events_last_60s": events_last_60s,
    }


def get_low_stock_items(
    store_id: str,
    limit: int = 25,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    """Return low-stock and out-of-stock SKUs for store_id ordered by lowest total stock."""
    ensure_erp_db(db_path)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT *, (floor_stock + backroom_stock) AS total_stock
                FROM inventory
                WHERE store_id = ? AND (floor_stock + backroom_stock) <= low_stock_threshold
                ORDER BY total_stock ASC, product_id ASC
                LIMIT ?
                """,
                (store_id, limit),
            ).fetchall()
        finally:
            conn.close()
    return [dict(row) for row in rows]


def get_store_catalog_items(
    store_id: str,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    """Return all SKUs and current stock for store_id (for demo controls)."""
    ensure_erp_db(db_path)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT product_id, product_name, brand, floor_stock, backroom_stock, aisle_bin
                FROM inventory
                WHERE store_id = ?
                ORDER BY CAST(product_id AS INTEGER) ASC, product_id ASC
                """,
                (store_id,),
            ).fetchall()
        finally:
            conn.close()
    return [dict(row) for row in rows]


def _log_event_and_update(
    conn: sqlite3.Connection,
    *,
    store_id: str,
    product_id: str,
    product_name: str,
    event_type: str,
    delta: int,
    floor_after: int,
    backroom_after: int,
    note: str,
    active_promo: str | None = None,
) -> str:
    now = _now_iso()
    if active_promo is not None:
        conn.execute(
            """
            UPDATE inventory
            SET floor_stock = ?, backroom_stock = ?, active_promo = ?, updated_at = ?
            WHERE product_id = ? AND store_id = ?
            """,
            (floor_after, backroom_after, active_promo, now, product_id, store_id),
        )
    else:
        conn.execute(
            """
            UPDATE inventory
            SET floor_stock = ?, backroom_stock = ?, updated_at = ?
            WHERE product_id = ? AND store_id = ?
            """,
            (floor_after, backroom_after, now, product_id, store_id),
        )

    conn.execute(
        """
        INSERT INTO erp_events (
            timestamp, store_id, product_id, product_name, event_type,
            delta, floor_after, backroom_after, note
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            now,
            store_id,
            product_id,
            product_name,
            event_type,
            delta,
            floor_after,
            backroom_after,
            note,
        ),
    )
    return now


# Shared cooldown tracker so simulated events do not immediately undo manual overrides.
_MANUAL_COOLDOWNS: dict[tuple[str, str], float] = {}


def manual_update_stock(
    product_id: str,
    store_id: str,
    floor_stock: int,
    backroom_stock: int,
    note: str = "Manual ERP override",
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, object]:
    """Update inventory levels directly and log a MANUAL_OVERRIDE event."""
    ensure_erp_db(db_path)
    pid = str(product_id).strip()
    new_floor = max(0, int(floor_stock))
    new_backroom = max(0, int(backroom_stock))

    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            row = conn.execute(
                "SELECT * FROM inventory WHERE product_id = ? AND store_id = ?",
                (pid, store_id),
            ).fetchone()
            if row is None:
                raise KeyError(
                    f"Product '{pid}' not found in store '{store_id}'."
                )

            old_total = int(row["floor_stock"]) + int(row["backroom_stock"])
            delta = (new_floor + new_backroom) - old_total
            _log_event_and_update(
                conn,
                store_id=store_id,
                product_id=pid,
                product_name=row["product_name"],
                event_type="MANUAL_OVERRIDE",
                delta=delta,
                floor_after=new_floor,
                backroom_after=new_backroom,
                note=note,
            )
            conn.commit()
            _MANUAL_COOLDOWNS[(pid, store_id)] = (
                time.monotonic() + MANUAL_OVERRIDE_COOLDOWN_SECONDS
            )
        finally:
            conn.close()

    return get_live_inventory([pid], store_id, db_path=db_path)[pid]


def transfer_from_nearby(
    product_id: str,
    dest_store_id: str,
    qty: int = 4,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, object]:
    """Transfer stock into dest_store_id from the sibling branch with the highest stock."""
    ensure_erp_db(db_path)
    pid = str(product_id).strip()
    qty = max(1, int(qty))

    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                "SELECT * FROM inventory WHERE product_id = ?",
                (pid,),
            ).fetchall()
            by_store = {row["store_id"]: row for row in rows}
            if dest_store_id not in by_store:
                raise KeyError(
                    f"Product '{pid}' not found in store '{dest_store_id}'."
                )

            candidates = [
                row
                for s_id, row in by_store.items()
                if s_id != dest_store_id
                and (int(row["floor_stock"]) + int(row["backroom_stock"])) > 0
            ]
            if not candidates:
                raise ValueError(
                    f"No nearby branch has stock for product '{pid}'."
                )

            source = max(
                candidates,
                key=lambda r: int(r["backroom_stock"]) + int(r["floor_stock"]),
            )
            src_store = source["store_id"]
            src_floor = int(source["floor_stock"])
            src_backroom = int(source["backroom_stock"])
            moved = min(qty, src_floor + src_backroom)
            take_back = min(moved, src_backroom)
            take_floor = moved - take_back

            dest = by_store[dest_store_id]
            _log_event_and_update(
                conn,
                store_id=src_store,
                product_id=pid,
                product_name=source["product_name"],
                event_type="BRANCH_TRANSFER",
                delta=-moved,
                floor_after=src_floor - take_floor,
                backroom_after=src_backroom - take_back,
                note=f"Transferred {moved} units to {dest_store_id}",
            )
            _log_event_and_update(
                conn,
                store_id=dest_store_id,
                product_id=pid,
                product_name=dest["product_name"],
                event_type="BRANCH_TRANSFER",
                delta=moved,
                floor_after=int(dest["floor_stock"]) + moved,
                backroom_after=int(dest["backroom_stock"]),
                note=f"Pulled {moved} units from {src_store}",
            )
            conn.commit()
            _MANUAL_COOLDOWNS[(pid, dest_store_id)] = (
                time.monotonic() + MANUAL_OVERRIDE_COOLDOWN_SECONDS
            )
        finally:
            conn.close()

    return get_live_inventory([pid], dest_store_id, db_path=db_path)[pid]


def get_cross_branch_catalog(
    store_id: str,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, object]]:
    """Return all SKUs at store_id alongside total stock across every branch."""
    ensure_erp_db(db_path)
    with _DB_LOCK:
        conn = _connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT * FROM inventory
                ORDER BY CAST(product_id AS INTEGER) ASC, product_id ASC
                """
            ).fetchall()
        finally:
            conn.close()

    grouped: dict[str, dict[str, sqlite3.Row]] = {}
    for row in rows:
        grouped.setdefault(row["product_id"], {})[row["store_id"]] = row

    items: list[dict[str, object]] = []
    for pid, store_map in grouped.items():
        if store_id not in store_map:
            continue
        cur = store_map[store_id]
        branches = {
            s: int(store_map[s]["floor_stock"]) + int(store_map[s]["backroom_stock"])
            for s in STORES
            if s in store_map
        }
        item = _format_inventory_row(
            cur, {s: qty for s, qty in branches.items() if s != store_id}
        )
        item["branches"] = branches
        items.append(item)
    return items


class ERPStreamSimulator:
    """Thread-safe daemon worker generating realistic live retail ERP events."""

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        catalog_path: str = DEFAULT_CATALOG_PATH,
        interval_seconds: float = 3.0,
    ) -> None:
        self.db_path = db_path
        self.catalog_path = catalog_path
        self._interval = max(1.0, float(interval_seconds))
        self._enabled = True
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._state_lock = threading.Lock()
        self._priority_pids: deque[str] = deque(maxlen=25)
        self._thread: threading.Thread | None = None
        self._rng = random.Random()
        ensure_erp_db(self.db_path, self.catalog_path)

    def start(self) -> None:
        """Start the background simulator daemon once."""
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop, name="ERPStreamSimulator", daemon=True
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the simulator thread to stop and wait briefly."""
        self._stop_event.set()
        self._wake_event.set()
        with self._state_lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def set_enabled(self, enabled: bool) -> None:
        with self._state_lock:
            self._enabled = bool(enabled)
        self._wake_event.set()

    def is_enabled(self) -> bool:
        with self._state_lock:
            return self._enabled

    def set_interval(self, seconds: float) -> None:
        with self._state_lock:
            self._interval = max(1.0, float(seconds))
        self._wake_event.set()

    def get_interval(self) -> float:
        with self._state_lock:
            return self._interval

    def prioritize_products(self, product_ids: list[str]) -> None:
        """Bias upcoming simulated events toward recently queried ProductIDs."""
        with self._state_lock:
            for pid in product_ids:
                clean = str(pid).strip()
                if clean and clean not in self._priority_pids:
                    self._priority_pids.append(clean)

    def _run_loop(self) -> None:
        # Emit an initial event promptly so live feeds show activity right after launch.
        initial_delay = 0.8
        self._stop_event.wait(initial_delay)
        while not self._stop_event.is_set():
            if self.is_enabled():
                try:
                    self.step_once()
                except Exception:
                    pass
            wait_time = self.get_interval()
            self._wake_event.wait(timeout=wait_time)
            self._wake_event.clear()

    def step_once(self) -> dict[str, object] | None:
        """Execute a single simulated ERP transaction against SQLite."""
        with _DB_LOCK:
            conn = _connect(self.db_path)
            try:
                now_mono = time.monotonic()
                with self._state_lock:
                    priority_list = list(self._priority_pids)

                row = None
                if priority_list and self._rng.random() < 0.45:
                    placeholders = ",".join("?" for _ in priority_list)
                    candidates = conn.execute(
                        f"SELECT * FROM inventory WHERE product_id IN ({placeholders})",
                        priority_list,
                    ).fetchall()
                    candidates = [
                        c
                        for c in candidates
                        if _MANUAL_COOLDOWNS.get((c["product_id"], c["store_id"]), 0.0)
                        <= now_mono
                    ]
                    if candidates:
                        row = self._rng.choice(candidates)

                if row is None:
                    sample_rows = conn.execute(
                        "SELECT * FROM inventory ORDER BY RANDOM() LIMIT 15"
                    ).fetchall()
                    eligible = [
                        c
                        for c in sample_rows
                        if _MANUAL_COOLDOWNS.get((c["product_id"], c["store_id"]), 0.0)
                        <= now_mono
                    ]
                    if not eligible:
                        return None
                    row = eligible[0]

                pid = row["product_id"]
                store_id = row["store_id"]
                name = row["product_name"]
                floor = int(row["floor_stock"])
                backroom = int(row["backroom_stock"])

                roll = self._rng.random()
                if floor > 0 and roll < 0.55:
                    sold = min(floor, self._rng.randint(1, 2))
                    new_floor = floor - sold
                    new_backroom = backroom
                    note = f"POS checkout (-{sold} floor)"
                    if new_floor <= 1 and new_backroom > 0 and self._rng.random() < 0.4:
                        pulled = min(4, new_backroom)
                        new_floor += pulled
                        new_backroom -= pulled
                        note += f"; pulled {pulled} from backroom"
                    event_type = "POS_SALE"
                    delta = -sold
                    new_promo = None
                elif roll < 0.80:
                    added = self._rng.randint(4, 10)
                    new_floor = floor
                    new_backroom = backroom + added
                    event_type = "BACKROOM_RESTOCK"
                    delta = added
                    note = f"Receiving dock restock (+{added} backroom)"
                    new_promo = None
                elif roll < 0.90 and backroom > 0:
                    moved = min(backroom, self._rng.randint(2, 4))
                    other_stores = [s for s in STORES if s != store_id]
                    dest_store = self._rng.choice(other_stores)
                    dest_row = conn.execute(
                        "SELECT floor_stock, backroom_stock FROM inventory WHERE product_id = ? AND store_id = ?",
                        (pid, dest_store),
                    ).fetchone()
                    if dest_row is None:
                        return None
                    new_floor = floor
                    new_backroom = backroom - moved
                    event_type = "BRANCH_TRANSFER"
                    delta = -moved
                    note = f"Transferred {moved} units to {dest_store}"
                    new_promo = None
                    _log_event_and_update(
                        conn,
                        store_id=dest_store,
                        product_id=pid,
                        product_name=name,
                        event_type="BRANCH_TRANSFER",
                        delta=moved,
                        floor_after=int(dest_row["floor_stock"]),
                        backroom_after=int(dest_row["backroom_stock"]) + moved,
                        note=f"Received {moved} units from {store_id}",
                    )
                else:
                    current_promo = row["active_promo"]
                    choices = [p for p in PROMO_CATALOG if p != current_promo]
                    new_promo = self._rng.choice(choices)
                    new_floor = floor
                    new_backroom = backroom
                    event_type = "PROMO_UPDATE"
                    delta = 0
                    note = (
                        f"Promo set: {new_promo}"
                        if new_promo
                        else "Promo ended"
                    )

                ts = _log_event_and_update(
                    conn,
                    store_id=store_id,
                    product_id=pid,
                    product_name=name,
                    event_type=event_type,
                    delta=delta,
                    floor_after=new_floor,
                    backroom_after=new_backroom,
                    note=note,
                    active_promo=new_promo,
                )
                conn.commit()
                return {
                    "timestamp": ts,
                    "store_id": store_id,
                    "product_id": pid,
                    "product_name": name,
                    "event_type": event_type,
                    "delta": delta,
                    "floor_after": new_floor,
                    "backroom_after": new_backroom,
                    "note": note,
                }
            finally:
                conn.close()
