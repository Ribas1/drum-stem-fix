"""Conservative phrase-level cymbal suggestions for private review."""
from collections import Counter, defaultdict

import numpy as np

from .cymbal_context import SHELL
from .cymbal_identity import profile, signature
from .cymbal_phrase import path, phrases
from .recovery import validate


def suggest(source, rows, labels, protected=()):
    """Flag isolated switches only with consistent sound on both sides."""
    validate(source, rows)
    groups = defaultdict(list)
    for t, note, velocity in sorted(rows):
        if note not in SHELL:
            groups[t].append((note, velocity))
    times = sorted(groups)
    index = {t: i for i, t in enumerate(times)}
    proposals = []
    for chain in phrases(times):
        section = []
        for t in chain + [None]:
            if section and (t is None or any(section[-1] <= b and t >= a for a, b in protected)):
                proposals.extend(_section(source, groups, labels, section))
                section = []
            if t is None:
                break
            j = index[t]
            # Do not collapse layers or use an overlapping attack as a reference.
            if (len(groups[t]) != 1 or groups[t][0][0] not in labels
                    or (t+180)*48 > len(source)
                    or (j and t-times[j-1] < 180)
                    or (j+1 < len(times) and times[j+1]-t < 180)
                    or any(t-16 <= b and t+180 >= a for a, b in protected)):
                proposals.extend(_section(source, groups, labels, section))
                section = []
            else:
                section.append(t)
    return sorted(proposals)


def _section(source, groups, labels, times):
    if len(times) < 5:
        return []
    notes = [groups[t][0][0] for t in times]
    chosen, count = Counter(notes).most_common(1)[0]
    if count < .75*len(times) or count == len(times):
        return []
    profiles = np.stack([profile(source[t*48:(t+180)*48]) for t in times])
    features = signature(profiles)
    route = path(features, notes)
    center = np.median(features[np.array(notes) == chosen], axis=0)
    out = []
    for i in range(2, len(times)-2):
        if notes[i] == chosen or route[i] != chosen:
            continue
        if any(notes[j] != chosen for j in (i-2, i-1, i+1, i+2)):
            continue
        if labels[chosen].endswith('hat') != labels[notes[i]].endswith('hat'):
            continue
        if np.min(profiles[i-2:i+3].mean(axis=(1, 2, 3))) < 1e-10:
            continue
        if np.mean(abs(features[i]-center)) <= 1.5:
            t = times[i]
            out.append((t, notes[i], chosen, groups[t][0][1]))
    return out
