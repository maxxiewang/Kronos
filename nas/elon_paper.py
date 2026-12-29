"""Simulate a $10 No purchase against displayed asks. No exchange order API."""
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

BUDGET = 10.0
STATE = Path(os.environ["KRONOS_DB"]).parent if "KRONOS_DB" in os.environ else Path(__file__).resolve().parents[1] / "outputs/elon"
DB = Path(os.getenv("ELON_PAPER_DB", STATE / "elon-auto.sqlite3"))


def quote(book, rate):
    asks = sorted((float(level["price"]), float(level["size"])) for level in book.get("asks", [])
                  if float(level["size"]) > 0 and 0 < float(level["price"]) < 1)
    if not asks:
        return None
    limit = min(1 - float(book["tick_size"]), asks[0][0] + 0.01)
    spent = fees = shares = depth = 0.0
    fills = []
    for price, size in asks:
        if price > limit + 1e-10:
            break
        fee = rate * price * (1 - price)
        depth += size * (price + fee)
        if spent >= BUDGET - 1e-8:
            continue
        quantity = min(size, (BUDGET - spent) / (price + fee))
        spent += quantity * (price + fee)
        fees += quantity * fee
        shares += quantity
        fills.append(dict(price=price, quantity=quantity, available=size))
    if not shares:
        return None
    minimum = float(book["min_order_size"])
    return dict(ask=asks[0][0], limit=limit, depth=depth, shares=shares, fees=fees,
                average=(spent - fees) / shares, cost=spent / shares, minimum=minimum,
                full=spent >= BUDGET - 1e-8 and shares >= minimum, fills=fills,
                book_time=int(book["timestamp"]) / 1000, win=shares - spent, spent=spent)


def candidate(rows, known):
    eligible = [row for row in rows if row["low"] > known and row["quote"]
                and row["state"] != "已关闭" and 0.8 <= row["ask"] < 0.98
                and row["probability"] >= 0.9]
    return max(eligible, key=lambda row: row["edge"], default=None)


def initialize():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS monitor (id INTEGER PRIMARY KEY, tick INTEGER, status TEXT, windows TEXT);
            CREATE TABLE IF NOT EXISTS snapshots (slug TEXT PRIMARY KEY, tick INTEGER, payload TEXT);
            CREATE TABLE IF NOT EXISTS decisions (
                slug TEXT, slot INTEGER, reason TEXT, PRIMARY KEY(slug, slot));
            CREATE TABLE IF NOT EXISTS orders (
                slug TEXT PRIMARY KEY, payload TEXT, won INTEGER);
        """)


def heartbeat(tick, status, windows=None):
    with closing(sqlite3.connect(DB)) as db, db:
        if windows is None:
            db.execute("UPDATE monitor SET tick=?,status=? WHERE id=1", (tick, status))
        else:
            db.execute("INSERT OR REPLACE INTO monitor VALUES(1,?,?,?)", (tick, status, json.dumps(windows)))
            db.execute("DELETE FROM snapshots WHERE tick < ?", (tick - 86400,))


def decision(data, now):
    eligible = [row for row in data["rows"] if row["state"] == "符合初筛"]
    if not eligible:
        return None, "无合格档位" if data["has_quotes"] else "未取得卖价"
    fresh = [row for row in eligible if abs(now - row["quote"]["book_time"]) <= 60]
    if not fresh:
        return None, "报价已过期"
    full = [row for row in fresh if row["quote"]["full"]]
    if not full:
        return None, "卖盘深度或份数不足"
    row = max(full, key=lambda item: item["edge"])
    return row, f"模拟买入 {row['title']} No"


def save(data, tick, now):
    window = data["window"]
    slug = window["slug"]
    end = window["end"]
    slot = end - ((end - tick + 899) // 900) * 900
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("INSERT OR REPLACE INTO snapshots VALUES(?,?,?)", (slug, tick, json.dumps(data)))
        if not 900 <= end - slot <= 10800 or not slot <= now < slot + 60:
            return
        if db.execute("SELECT 1 FROM orders WHERE slug=?", (slug,)).fetchone():
            return
        row, reason = decision(data, now)
        inserted = db.execute("INSERT OR IGNORE INTO decisions VALUES(?,?,?)", (slug, slot, reason))
        if inserted.rowcount and row:
            order = dict(window=window, known=data["known"], updated=data["updated"],
                         features=data["features"], row=row, timestamp=now)
            db.execute("INSERT INTO orders(slug,payload) VALUES(?,?)", (slug, json.dumps(order)))


def pending():
    with closing(sqlite3.connect(DB)) as db:
        return [json.loads(row[0]) for row in db.execute("SELECT payload FROM orders WHERE won IS NULL")]


def settle(order, event):
    market = next(m for m in event["markets"] if m["groupItemTitle"] == order["row"]["title"])
    if not market["closed"]:
        return
    index = json.loads(market["outcomes"]).index("No")
    price = float(json.loads(market["outcomePrices"])[index])
    if price in (0, 1):
        with closing(sqlite3.connect(DB)) as db, db:
            db.execute("UPDATE orders SET won=? WHERE slug=? AND won IS NULL",
                       (int(price), order["window"]["slug"]))


def dashboard(slug, now):
    result = dict(data=None, orders=[], current=None, checks=[], status="等待后台启动", heartbeat=None)
    if not DB.exists():
        return result
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        monitor = db.execute("SELECT tick,status,windows FROM monitor WHERE id=1").fetchone()
        if not monitor:
            return result
        tick, status, raw = monitor
        result.update(heartbeat=tick, status="后台更新超时" if now - tick > 150 else status)
        orders = [dict(json.loads(payload), won=won) for payload, won in
                  db.execute("SELECT payload,won FROM orders ORDER BY rowid DESC")]
        result["orders"] = orders
        windows = [window for window in json.loads(raw) if window["end"] > now]
        if not windows:
            return result
        window = next((item for item in windows if item["slug"] == slug), windows[0])
        key = window["slug"]
        result["windows"] = windows
        saved = db.execute("SELECT tick,payload FROM snapshots WHERE slug=?", (key,)).fetchone()
        if saved:
            result["data"] = dict(json.loads(saved[1]), windows=windows, stale=now - saved[0] > 150)
        result["current"] = next((order for order in orders if order["window"]["slug"] == key), None)
        result["checks"] = db.execute("SELECT slot,reason FROM decisions WHERE slug=? ORDER BY slot DESC", (key,)).fetchall()
        cutoff = result["current"]["timestamp"] if result["current"] else now
        slots = [window["end"] - offset * 900 for offset in range(12, 0, -1)]
        result["next_check"] = next((slot for slot in slots if slot > now), None)
        result["missed"] = sum(slot + 60 <= cutoff and slot not in dict(result["checks"]) for slot in slots)
    return result
