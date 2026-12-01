"""Prefer a fresh bridging pair when the newest pair would break B1 history."""


MAX_SKEW_NS = 20_000_000
MAX_HISTORY_GAP_NS = 70_000_000
MAX_BRIDGE_AGE_NS = 50_000_000


def stamp(pair):
    return max(row["host_monotonic_ns"] for row in pair)


def select_pair(groups, last, now):
    if not groups[0] or not groups[1]:
        return None
    newest = None
    for first in reversed(groups[0]):
        t = first["host_monotonic_ns"]
        second = min(groups[1], key=lambda row: abs(row["host_monotonic_ns"]-t))
        if abs(second["host_monotonic_ns"]-t) > MAX_SKEW_NS:
            continue
        pair = (first, second)
        pair_stamp = stamp(pair)
        if pair_stamp <= last:
            continue
        if newest is None:
            newest = pair
            if not last or pair_stamp-last <= MAX_HISTORY_GAP_NS:
                return newest
        if pair_stamp-last <= MAX_HISTORY_GAP_NS and 0 <= now-pair_stamp <= MAX_BRIDGE_AGE_NS:
            return pair
    return newest
