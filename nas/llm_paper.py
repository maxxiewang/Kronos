"""Read-only Polymarket simulation. No order signing or submission."""
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
import math
import os

MAX_DELAY = 10  # seconds, measured from model response and exchange book timestamp


def settings():
    budget = Decimal(os.getenv("LLM_PM_BUDGET_USD", "10"))
    cap = Decimal(os.getenv("LLM_PM_CAP_CENTS", "100")) / 100
    if (not budget.is_finite() or not cap.is_finite() or budget < 1
            or budget != budget.quantize(Decimal("0.01")) or not 0 < cap <= 1):
        raise ValueError("Invalid LLM_PM_BUDGET_USD or LLM_PM_CAP_CENTS")
    return budget, cap


def simulate(market, decision, received, book):
    budget, cap = settings()
    order = dict(budget=float(budget), cap=float(cap), side=decision)

    def reject(reason):
        return dict(order, status="rejected", reason=reason)

    if not book:
        return reject("盘口请求失败")
    if (not market.get("condition") or book.get("condition") != market["condition"]
            or book.get("asset_id") != market["tokens"][decision.title()]):
        return reject("盘口市场或方向代币不匹配")
    fetched, timestamp = book["fetched_at"], book["timestamp"]
    if not (market["start"] <= received <= fetched < market["end"]
            and market["start"] <= timestamp < market["end"]):
        return reject("快照不在本场有效时间内")
    if fetched-received > MAX_DELAY or not -2 <= fetched-timestamp <= MAX_DELAY:
        return reject("盘口过旧或取价超时")
    if not book["asks"]:
        return reject("卖盘为空")
    if book.get("bid") and book["bid"] >= book["ask"]:
        return reject("盘口买卖价交叉")
    if not math.isfinite(book["min_size"]) or book["min_size"] <= 0:
        return reject("最小单量无效")

    rate = market.get("taker_rate")
    fills = []
    spent = shares = fees = Decimal(0)
    for price, size in book["asks"]:
        p = Decimal(str(price))
        if p > cap or spent >= budget:
            break
        qty = min(Decimal(str(size)), (budget-spent)/p).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
        if not qty:
            break
        fee = None
        if rate is not None:
            fee = (qty*Decimal(str(rate))*p*(1-p)).quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP)
            fees += fee
        fills.append(dict(price=price, shares=float(qty), fee=float(fee) if fee is not None else None))
        shares += qty
        spent += qty*p
    if not shares:
        return reject("限价内无可买深度")
    if shares < Decimal(str(book["min_size"])):
        return reject("可买份数低于最小单量")
    return dict(order, status="partial" if budget-spent >= Decimal("0.01") else "filled",
                fills=fills, spent=float(spent), shares=float(shares), average=float(spent/shares),
                rate=rate, fee=float(fees) if rate is not None else None)


def position(entry, winner):
    """Immutable entry plus the official result determine the entire position."""
    if not entry or entry["status"] == "rejected" or not winner:
        return entry
    payout = entry["shares"] if winner == entry["side"] else 0
    gross = payout-entry["spent"]
    return dict(entry, payout=payout, gross=gross,
                net=gross-entry["fee"] if entry["fee"] is not None else None)
