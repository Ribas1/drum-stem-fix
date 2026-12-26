"""Conservative, non-destructive edits for aligned alternative drafts."""
from collections import Counter


def proposals(reviews, rows):
    """Pool compatible snare evidence and require consensus for sustained hats.

    Input drafts share a timeline. All must lack the snare and contain the
    accompanying kick. Changes are suggestions, never deletions.
    """
    if not reviews or len(reviews) != len(rows):
        raise ValueError('Provide one review per draft')
    result = []
    grouped = {}
    for review in reviews:
        for item in review:
            if item.get('suggest') or item.get('extend'):
                grouped.setdefault((item['ms'], item['lane']), []).append(item)
    for (t, lane), items in sorted(grouped.items()):
        if lane == 'snare':
            if any(not any(abs(u-t) <= 22 and k in (35, 36) for u,k,v in draft)
                   or any(abs(u-t) <= 55 and k in (37,38,40,41,43,45,47,48,50)
                          for u,k,v in draft) for draft in rows):
                continue
            if any(abs(t-r['ms']) < 55 and r['lane'] == lane for r in result):
                continue
            result.append(dict(ms=t, lane=lane, velocity=min(i['velocity'] for i in items)))
        elif lane == 'hat':
            if not all(any(i.get('extend') and i['ms'] == t and i['state'] == items[0]['state']
                           for i in review) for review in reviews):
                continue
            if all(any(u == t and k == 42 for u,k,v in draft) for draft in rows):
                result.append(dict(ms=t, lane=lane, state=items[0]['state'],
                                   drop_db=items[0]['drop_db']))
    return result


def apply(rows, edits, hat_map):
    """Return a new list of (ms, note, velocity) tuples. Require explicit kit mapping."""
    out = list(rows)
    for item in edits:
        t = item['ms']
        if item['lane'] == 'snare':
            if any(k in (37,38,40) and abs(u-t) <= 55 for u,k,v in out):
                raise ValueError('Snare collision')
            out.append((t, 38, item['velocity']))
        elif item['lane'] == 'hat':
            idx, = [i for i,(u,k,v) in enumerate(out) if u == t and k == 42]
            out[idx] = (t, hat_map[item['state']], out[idx][2])
        else:
            raise ValueError('Unsupported edit')
    if any(n > 1 for n in Counter((t,k) for t,k,v in out).values()):
        raise ValueError('Duplicate hit')
    if any(t < 0 or not 0 <= k <= 127 or not 1 <= v <= 127 for t,k,v in out):
        raise ValueError('Invalid event')
    return sorted(out)
