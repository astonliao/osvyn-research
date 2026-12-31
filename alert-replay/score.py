"""Group actual observed alarms. Never impute evidence into a missing slot."""


def group(positive, missing, policy):
    if policy not in ('runs','any','missing'):
        raise ValueError('unknown policy')
    alerts = []
    last = None
    for t in positive:
        if type(t) is not int or t<0 or t in missing or (last is not None and t<=last):
            raise ValueError('positive slots must be observed and strictly increasing')
        if last is None or t-last>2 or (t-last==2 and
                not (policy=='any' or (policy=='missing' and t-1 in missing))):
            alerts.append([])
        alerts[-1].append(t)
        last = t
    return alerts


def evaluate(truth, alerts):
    if truth!=sorted(truth) or any(a<0 or b<a for a,b in truth):
        raise ValueError('expected sorted inclusive intervals')
    found = {}
    false = repeat = 0
    for alert in alerts:
        overlaps = False
        for t in alert:
            hit = False
            for i,(a,b) in enumerate(truth):
                if a<=t<=b:
                    overlaps = True
                    if i not in found:
                        found[i] = t-a
                        hit = True
                        break
            if hit:
                break
        else:
            if overlaps:
                repeat += 1
            else:
                false += 1
    return dict(detected=found, false=false, repeat=repeat)
