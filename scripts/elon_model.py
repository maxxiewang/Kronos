"""Shared historical-neighbor model for live previews and replay."""
import math
import re
from bisect import bisect_left
from functools import lru_cache

if __package__:
    from .download_elon_post_markets import timestamp
else:
    from download_elon_post_markets import timestamp

DAY = 86400


class Posts:
    def __init__(self, rows):
        self.posts = sorted((timestamp(created), timestamp(imported)) for created, imported in rows)
        self.features = lru_cache(maxsize=65536)(self.features)
        self.increments = lru_cache(maxsize=4096)(self.increments)
        self.created = [created for created, _ in self.posts]

    def features(self, tick):
        start, end = bisect_left(self.created, tick - DAY), bisect_left(self.created, tick)
        ages = [tick - created for created, imported in self.posts[start:end] if imported <= tick]
        return (sum(age <= 3600 for age in ages), sum(age <= 21600 for age in ages), len(ages))

    def samples(self, tick, remaining):
        current = self.features(tick)
        current_log = tuple(math.log1p(count) for count in current)
        references = []
        for days in range(1, 61):
            reference = tick - days * DAY
            if reference + remaining > tick:
                continue
            features = self.features(reference)
            distance = sum(weight * abs(actual - math.log1p(count)) for weight, actual, count in zip((1, 1, 0.6), current_log, features))
            references.append((distance, reference, features[-1]))
        references.sort(key=lambda row: row[0])
        # Subtract the posts already visible at the reference time. This includes
        # any then-unimported posts from the preceding 24 hours in the increment.
        return tuple(
            (reference, bisect_left(self.created, reference + remaining) - bisect_left(self.created, reference - DAY) - visible)
            for _, reference, visible in references[:30]
        )

    def increments(self, tick, remaining):
        return tuple(count for _, count in self.samples(tick, remaining))

    def event_count(self, start, tick, visible=True):
        first, last = bisect_left(self.created, start), bisect_left(self.created, tick)
        if not visible:
            return last - first
        return sum(imported <= tick for _, imported in self.posts[first:last])


def bracket_range(title):
    numbers = [int(number) for number in re.findall(r"\d+", title)]
    if len(numbers) == 2:
        return tuple(numbers)
    if title.startswith("<"):
        return 0, numbers[0] - 1
    if title.endswith("+"):
        return numbers[0], math.inf
    raise ValueError(f"Unknown bracket {title!r}")


def probability_no(totals, low, high):
    inside = sum(low <= total <= high for total in totals)
    return 1 - (inside + 0.5) / (len(totals) + 1)
