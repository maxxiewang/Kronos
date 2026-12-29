"""Minute snapshots, quarter-hour paper decisions and official settlement."""
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from nas import elon, elon_paper

LOG = logging.getLogger("kronos.elon")


def poll(tick):
    with ThreadPoolExecutor(max_workers=4) as pool:
        future = pool.submit(elon.load_posts, tick)
        windows = elon.active_windows(tick)
        posts = future.result()
        tasks = {pool.submit(elon.forecast, window, posts, tick): window for window in windows}
        failures = 0
        for task in as_completed(tasks):
            try:
                data = task.result()
                elon_paper.save(data, tick, time.time())
                if not data["has_quotes"]:
                    failures += 1
            except Exception:
                failures += 1
                LOG.exception("Snapshot failed for %s", tasks[task]["slug"])
        status = f"{failures} 个盘口数据异常" if failures else "监控中"
        elon_paper.heartbeat(tick, status, windows)


def settle_due():
    for order in elon_paper.pending():
        window = order["window"]
        if window["end"] <= time.time():
            try:
                event = elon.fetch(elon.GAMMA + "/slug/" + window["slug"])
                elon_paper.settle(order, event)
            except Exception:
                LOG.exception("Settlement failed for %s", window["slug"])


def run():
    LOG.info("Musk Tweets monitor starting, database %s", elon_paper.DB)
    while True:
        tick = int(time.time())
        try:
            elon_paper.initialize()
            try:
                poll(tick)
            except Exception:
                LOG.exception("Failed to refresh XTracker data")
                elon_paper.heartbeat(tick, "数据更新失败，等待重试")
            settle_due()
        except Exception:
            LOG.exception("Musk Tweets monitor will retry next minute")
        # Align to the clock, even after slow requests. Never replay missed slots.
        time.sleep(max(0, (tick // 60 + 1) * 60 - time.time()))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
