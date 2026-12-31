"""Paired percentile interval. The caller supplies one difference per unit."""
import statistics
import random


def interval(values):
    rng = random.Random(617)
    n = len(values)
    draws = sorted(sum(rng.choices(values, k=n))/n for _ in range(2000))
    return [round(x, 6) for x in (statistics.mean(values), draws[49], draws[1949])]
