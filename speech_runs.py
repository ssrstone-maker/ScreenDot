"""Follow contrasting pigments in the source's reading order inside closed balloons."""
import math
import cv2 as cv
import numpy as np


def bands(signal):
    edges = np.flatnonzero(np.diff(np.r_[False, signal, False]))
    return list(zip(edges[::2], edges[1::2]))


def pigments(tile, holes, tone, angle, vertical=True):
    """Measure lengths in ems so large emphasis doesn't swallow normal text."""
    hsv = cv.cvtColor(tile, cv.COLOR_RGB2HSV)
    h, s, v = cv.split(hsv)
    contrast = np.max(abs(tile.astype(float) - tone), axis=2)
    dark = (v < 95) & (holes > 0)
    vivid = (v > 140) & (s > 142) & (holes > 0) & (contrast > 110)
    if vivid.sum() < 18:
        return []
    groups = [dark] if dark.sum() >= 16 else []
    while vivid.any() and len(groups) < 6:
        peak = int(np.bincount(h[vivid]).argmax())
        diff = abs(h.astype(int) - peak)
        selected = vivid & ((diff <= 12) | (diff >= 168))
        if selected.sum() < max(16, .042 * holes.sum()):
            break
        groups.append(selected)
        vivid &= ~selected
    if len(groups) < 2:
        return []
    labels = np.zeros_like(holes)
    palette = []
    for i, mask in enumerate(groups, 1):
        labels[mask] = i
        palette.append(tuple(map(int, np.median(tile[mask], axis=0))))
    y, x = np.where(labels)
    ink = labels[y, x]
    rad = math.radians(angle)
    c, s = math.cos(rad), math.sin(rad)
    u, v = np.rint(x*c+y*s).astype(int), np.rint(y*c-x*s).astype(int)
    if not vertical:
        u, v = v, u
    u -= u.min()
    v -= v.min()
    counts = np.bincount(u)
    strips = bands(counts >= max(1, .04 * counts.max()))
    if vertical:
        strips.reverse()
    runs = []
    for start, end in strips:
        subset = (u >= start) & (u < end)
        if subset.sum() < 10:
            continue
        hist = np.zeros((v.max()+1, len(groups)), np.int32)
        np.add.at(hist, (v[subset], ink[subset]-1), 1)
        active = hist.max(1) > 0
        order = np.where(active, hist.argmax(1), -1)
        pos = np.flatnonzero(active)
        for segment in np.split(pos, np.flatnonzero(np.diff(order[pos]))+1):
            color = palette[order[segment[0]]]
            if hist[segment].sum() < max(6, .002 * len(ink)):
                continue
            amount = (segment[-1]-segment[0]+1)/max(5, end-start)
            if amount < .19:
                continue
            if runs and runs[-1][0] == color:
                amount += runs.pop()[1]
            runs.append((color, float(amount)))
    return runs if 2 <= len(runs) <= 16 else []


def lettering_colors(text, runs):
    """Move proportional boundaries to nearby Korean word/particle breaks."""
    compact = ''.join(text.split())
    n = len(compact)
    if not runs or n < len(runs):
        return []
    edges = set(np.cumsum([len(w) for w in text.split()]))
    stops = set('!！?？.,，…')
    particles = set('은는이가을를의와과에도로')
    total = sum(length for _, length in runs)
    # Score all boundaries together. Reserving a single punctuation mark
    # or particle in a short run should not split either adjacent noun.
    paths = {0:(0,[])}
    done = 0
    for i,(color,length) in enumerate(runs):
        done += length
        ideal = n*done/total
        vivid = max(color)-min(color)>90
        next_paths = {}
        options = [n] if i==len(runs)-1 else range(i+1,n-len(runs)+i+2)
        for k in options:
            if abs(k-ideal)>max(8,n*.23) and k!=n:
                continue
            boundary = 0
            if k<n:
                suffix = compact[k] in particles and k+1 in edges
                ending = compact[k:k+2] in ('일지','에서','으로','까지','부터','이다','이야','이라')
                if k not in edges and not suffix and not ending and compact[k] not in stops:
                    boundary += 6
                if compact[k] in stops and compact[k-1] in stops:
                    boundary += 6
                if not vivid and k not in edges and (suffix or ending):
                    boundary += 11
                if not vivid and k in edges and compact[k-1] in '은는' and i<len(runs)-1:
                    boundary -= 2
                if vivid and suffix and compact[k] not in '도' and k-1 not in edges:
                    boundary -= 2.6
                if vivid and ending:
                    boundary -= 5.5
                if k not in edges and suffix and compact[k] in '도':
                    boundary += 2
                if vivid and compact[k] in stops and runs[i+1][1]<1.3:
                    boundary -= 2
                if not vivid and compact[k-1] in stops:
                    boundary -= 1.5
            best = None
            for start,(score,steps) in paths.items():
                if start>=k:
                    continue
                cost = boundary + .75*abs(k-ideal)+.65*abs(k-start-n*length/total)
                if i and not vivid and length<1.65 and (i<len(runs)-1 or length<1.1):
                    if all(ch in particles or ch in stops for ch in compact[start:k]):
                        cost -= 5 if compact[start] in stops else 3
                    elif k in edges and start not in edges:
                        cost += 2
                if vivid and k in edges and compact[k-1] in '은는' and i<len(runs)-1:
                    cost += 2
                if not vivid and k==n and length>1.4 and all(ch in stops for ch in compact[start:k]):
                    cost += 4
                if vivid and start in edges and k not in edges and k-start<3 and compact[k:k+1] in particles:
                    cost += 5
                if best is None or score+cost<best[0]:
                    best = score+cost,steps+[k]
            if best:
                next_paths[k] = best
        paths = next_paths
    if n not in paths:
        return []
    colors = []
    for k,(color,_) in zip(paths[n][1],runs):
        colors.extend([color]*(k-len(colors)))
    return colors


def phrase_colors(text,base,emphasis,runs=None,occurrences=None):
    if not emphasis:return []
    compact=''.join(text.split())
    colors=[base]*len(compact)
    used=set()
    matched=False
    for i,(phrase,value) in enumerate(emphasis):
        part=''.join(phrase.split())
        if not part:continue
        count=occurrences[i] if occurrences and i<len(occurrences) else 0
        pos=0
        for _ in range(max(1,count)):
            start=compact.find(part,pos)
            if start<0:break
            pos=start+len(part)
        while not count and start in used:start=compact.find(part,start+1)
        if start<0:continue
        ink=tuple(bytes.fromhex(value[1:]))
        if runs:
            measured=min((p for p,_ in runs),key=lambda p:sum(abs(a-b) for a,b in zip(p,ink)))
            if max(abs(a-b) for a,b in zip(measured,ink))<72:ink=measured
        end=start+len(part)
        colors[start:end]=[ink]*len(part)
        used.update(range(start,end))
        matched=True
    if not matched:return []
    if runs and any(not any(max(abs(a-b) for a,b in zip(rgb,c))<72 for c in colors) for rgb,_ in runs):
        measured=lettering_colors(text,runs)
        if len(measured)==len(colors):
            for j,c in enumerate(measured):
                if j not in used:colors[j]=c
    return colors
