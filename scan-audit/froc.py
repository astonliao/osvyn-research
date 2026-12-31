"""Count complete studies before calculating sensitivity at a fixed false-positive budget."""
from bisect import bisect_right
import math


def inventory(roster, processed):
    """Require a unique, successful report for every expected scan, including zero marks."""
    expected = set(roster)
    if not expected or len(roster)!=len(expected) or not all(isinstance(x,str) and x.strip() for x in expected):
        raise ValueError('invalid roster')
    seen = set()
    for scan, done in processed:
        if scan not in expected or scan in seen or done is not True:
            raise ValueError('unknown, repeated or incomplete report')
        seen.add(scan)
    if seen != expected:
        raise ValueError('missing reports')
    return len(expected)


def curve(false_cumulative, new_hits, scans, references, budgets):
    """Each step drops a threshold. All tied marks must be counted in one step."""
    if (type(scans) is not int or type(references) is not int or min(scans,references)<=0
            or len(false_cumulative)!=len(new_hits) or sum(new_hits)>references
            or any(type(x) is not int or x<0 for x in [*false_cumulative,*new_hits])
            or list(false_cumulative)!=sorted(false_cumulative)
            or any(not math.isfinite(v) or v<0 for v in budgets)):
        raise ValueError('invalid counters or budget')
    cumulative = [0]
    for n in new_hits:
        cumulative.append(cumulative[-1]+n)
    return [cumulative[bisect_right(false_cumulative,math.floor(v*scans))]/references for v in budgets]
