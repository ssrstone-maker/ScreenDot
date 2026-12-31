"""Look for text in uncovered regions, independently of the page's dominant polarity.

Use the source detector cores *and* a new pass with spatially normalized
contrast.  Candidate crops always come from the unmodified source.  No
translated text or restoration pixels are used as recognition evidence.
"""
import re
import unicodedata

import cv2 as cv
import numpy as np
import text_regions as tx


def _contrast(a):
    # Standardize the local distance from the running background. Taking
    # absolute values reverses light-on-dark type and dark-on-light type
    # independently, even when both coexist inside the same patch.
    k = max(9, round(min(a.shape[:2]) * .045) | 1)
    delta = np.zeros(a.shape[:2], 'float32')
    for plane in cv.split(a):
        plane = plane.astype('float32')
        mean = cv.boxFilter(plane, -1, (k, k))
        var = cv.boxFilter(plane * plane, -1, (k, k)) - mean * mean
        score = np.abs(plane - mean) / np.sqrt(np.maximum(0, var) + 4)
        np.maximum(delta, score, out=delta)
    return cv.cvtColor(np.clip(220 - 164 * delta, 0, 255).astype('uint8'), cv.COLOR_GRAY2RGB)


def faint(tile, bg, delta, box):
    """Plan readable ink only for genuinely flat, near-invisible lettering.

    A valid line can have less contrast than the normal JPEG-noise cutoff.
    Require the same background on all four edges and a single, coherent
    ink colour. Never boost the underlying photograph or a whole rectangle.
    """
    peak = int(delta.max())
    if peak < 3 or peak >= 32:
        return
    edges = np.concatenate((delta[0], delta[-1], delta[:, 0], delta[:, -1]))
    if np.mean(edges <= 1) < .985:
        return
    core = delta >= .42 * peak
    if not .025 < core.mean() < .42:
        return
    l, t, w, h = cv.boundingRect(core.astype('uint8'))
    if min(w, h) < 6 or h < .27 * len(tile) or w < .27 * tile.shape[1]:
        return
    ink = np.median(tile[delta >= .85 * peak], axis=0)
    axis = ink - bg
    if np.max(np.abs(axis)) < .70 * peak:
        return
    diff = tile.astype('float32') - bg
    ratio = ((diff @ axis) / (axis @ axis)).clip(0, 1)
    residual = np.max(np.abs(diff - ratio[:, :, None]*axis), 2)
    if np.mean(residual > 2) > .004:
        return
    near = cv.dilate(core.astype('uint8'), np.ones((5, 5), 'uint8'))
    if np.count_nonzero((delta > 1) & (near == 0)) > .004 * delta.size:
        return
    mask = near & (delta > 0) & (residual <= 2)
    # Preserve original polarity when possible and keep chromatic variation.
    # Where the original is almost the colour of its background, favour
    # legibility over an imperceptible change of just a few RGB levels.
    weights = np.array([.2126, .7152, .0722])
    lighter = axis @ weights > 0
    if bg @ weights > 165:
        lighter = False
    elif bg @ weights < 90:
        lighter = True
    target = bg @ weights + (112 if lighter else -112)
    rgb = (ink + target - ink @ weights).round().clip(0, 255)
    return box, bg, mask.astype('uint8'), tuple(map(int, rgb)), core.mean() > .18, max(8, round(h*1.09)), True


def _covered(core, rows):
    # Ignore overlapping detector padding. Test the smaller *ink core*
    # against surviving boxes to keep tightly spaced lines independent.
    for box, _, _ in rows:
        l, t, r, b = box
        # Leave room for an adjacent line crossing through excess padding.
        # Do not narrow masks which represent an entire balloon or design.
        if type(box) == tuple or getattr(box, 'solid_label', False):
            # Margins scale with glyph size, never with line length. A
            # long strip can otherwise lose its first and last glyphs.
            dx = dy = min(r-l,b-t)*.13
            box = (l+dx, t+dy, r-dx, b-dy)
        if tx.covered(core, box) > .48 or tx.covered(box, core) > .62:
            return True
    return False


def _lang_candidates(mode):
    if mode == '자동':
        return ['japan', 'ch', 'en']
    return [{'일본어': 'japan', '중국어': 'ch', '영어': 'en'}[mode]]


def _key(s):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', s))


def _upright(tile, enhanced):
    """For an upright vertical line, pack glyphs in reading order for OCR.

    The dimensions and blank scanlines must support the grouping; a normal
    vertical crop can contain rules, a mix of font sizes, or two columns.
    """
    import print_regions

    h, w = tile.shape[:2]
    if w < 8 or h < 1.65 * w:
        return
    plane = max(cv.split(tile), key=lambda g: float(g.std()))
    _, ink = cv.threshold(plane, 0, 255, cv.THRESH_OTSU)
    if ink.mean() > 127:
        ink = 255 - ink
    if not .018 < ink.mean()/255 < .38:
        return
    runs = []
    for start, end in print_regions._runs(ink.any(1)):
        if runs and start - runs[-1][1] <= .08 * w:
            runs[-1][1] = end
        else:
            runs.append([start, end])
    if len(runs) < 2:
        return
    size = max(d - t for t, d in runs)
    x, _, width, _ = cv.boundingRect(ink)
    if not .24*w < size < 1.23*w or not .48*size <= width <= 1.65*size:
        return
    if any(d - t < .38*size for t, d in runs):
        return
    pad = max(1, size // 8)
    def pack(image):
        parts = []
        base = tuple(map(int, tx.backdrop(image)))
        for t, d in runs:
            delta = size - d + t
            parts.append(cv.copyMakeBorder(
                image[t:d, x:x+width], pad+delta//2, pad+delta-delta//2,
                pad//2, pad//2, cv.BORDER_CONSTANT, value=base))
        return np.hstack(parts)
    return pack(tile), pack(enhanced), len(runs)


def _candidate(tile, enhanced, mode, context):
    import scan, vision

    h, w = tile.shape[:2]
    # Sparse isolated symbols need context, not a guessed translation.
    if min(h, w) < 8 or w * h < 144:
        return
    count = None
    if h > w * 1.3:
        vertical = _upright(tile, enhanced)
        if vertical is None:
            return
        tile, enhanced, count = vertical
        h, w = tile.shape[:2]
    proposals = []
    views = [tile, enhanced]
    stretch = cv.normalize(tile, None, 0, 255, cv.NORM_MINMAX)
    if not np.array_equal(stretch, tile):
        views.append(stretch)
    # Vertical detector padding often catches part of the adjacent line.
    # Do not trim either end of the actual string.
    pad = max(1, round(.12*h))
    views.append(tile[pad:-pad])
    for model in _lang_candidates(mode):
        by_text = {}
        for crop in views:
            s, prob = vision.read(crop, model)
            if prob < .70:
                continue
            key = _key(s)
            pattern = '[A-Za-z]' if model == 'en' else '[一-鿿ぁ-ヺ]'
            # Mixed labels may contain Latin words and no kana. Keep the
            # complete source for source_guard; never infer CJK from Latin.
            isolated = (model != 'en' and .77 <= w/h <= 1.3 and
                        re.fullmatch('[一-鿿]', key) and prob >= .97)
            if len(re.findall(pattern, key)) < 2 and not isolated:
                continue
            if count is not None and len(key) != count:
                continue
            if len(key) > max(5, w / h * 5):
                continue
            if key in by_text:
                prev, score = by_text[key]
                if max(prob, score) >= .90 and prob + score >= 1.65:
                    lang = mode if mode != '자동' else scan.lang_of(s, context)
                    good = s if prob >= score else prev
                    proposals.append((prob + score, good, lang))
            if key not in by_text or prob > by_text[key][1]:
                by_text[key] = s, prob
    for choice in sorted(proposals, reverse=True):
        if len(_key(choice[1])) == 1:
            # A lone drawing can look like a character to one model. Ask
            # the complementary CJK recognizer before touching its pixels.
            checks = [vision.read(enhanced, script) for script in ('japan','ch')]
            if any(prob < .94 or _key(check) != _key(choice[1]) for check, prob in checks):
                continue
        return choice


def _label_rect(a, proposal):
    """Measure an isolated glyph group inside the detector's original core.

    Text padding used for long lines may cross a neighbouring icon, rule,
    or label. Vary the margin and require a clear border all around the ink.
    """

    x, y, r, d = proposal
    w, h = r - x, d - y
    unit = min(w,h)
    if unit < 5 or not .60 < w/h < 5:
        return
    valid = []
    for ratio in (.34, .45, .58, .76, .96):
        rect = tx.expand(proposal, unit*ratio, a.shape)
        l, t, z, b = rect
        crop = a[t:b,l:z]
        bg = tx.backdrop(crop)
        dist = tx.distance(crop, bg)
        peak = np.percentile(dist,95)
        if peak < 20:
            continue
        sides = np.concatenate((dist[0], dist[-1], dist[:,0], dist[:,-1]))
        if np.mean(sides < max(6, .24*peak)) < .965:
            continue
        ink = dist > .48*peak
        left, top, width, height = cv.boundingRect(ink.astype('uint8'))
        if min(width, height) < 8 or not .70 < width/height < 4.75:
            continue
        if not .065 < ink.mean() < .64:
            continue
        if not left or not top or left + width >= z-l or top + height >= b-t:
            continue
        if abs(l+left+width/2-(x+r)/2) > .40*unit or abs(t+top+height/2-(y+d)/2) > .40*unit:
            continue
        # Geometric markers and icon outlines have few crossings.
        counts = sum(np.percentile(np.sum(np.diff(ink.astype('int8'),axis=i)==1,i),90)
                     for i in (0,1))
        if counts < 3:
            continue
        valid.append((abs((min(z-l,b-t)/min(width,height))-1.30), rect))
    if valid:
        return min(valid)[1]


def _label_read(a, rect, mode, context):
    import scan, vision

    lang = '일본어' if mode=='자동' and re.search('[ぁ-ヺ]', context) else mode
    l,t,r,b = rect
    tile = a[t:b,l:r]
    bg = tx.backdrop(tile)
    delta = tx.distance(tile, bg)
    gray = cv.cvtColor(255-cv.normalize(delta, None, 0, 255, cv.NORM_MINMAX), cv.COLOR_GRAY2RGB)
    gap = max(2, round(min(tile.shape[:2]) * .13))
    extended = cv.copyMakeBorder(tile, gap,gap,gap,gap,cv.BORDER_CONSTANT, value=tuple(map(int,bg)))
    x,y,width,height = cv.boundingRect((delta > .34*np.percentile(delta,95)).astype('uint8'))
    inset = tx.expand((x,y,x+width,y+height), max(1,.06*min(width,height)), tile.shape)
    u,v,z,d = inset
    tight = tile[v:d,u:z]
    # A CJK recognizer may choose a visually similar, language-specific
    # character. Require agreement across scales in the requested script.
    # Use a second recognizer only to corroborate marginal single glyphs.
    choices = []
    for model in _lang_candidates(lang):
        readings = {}
        for crop in (tile, gray, extended, tight):
            text, score = vision.read(crop, model)
            key = _key(text)
            if not re.fullmatch('[A-Za-z]{2,5}' if model=='en' else '[一-鿿]|[一-鿿ぁ-ヺ]{2,4}', key):
                continue
            if score < (.91 if len(key)==1 else .88):
                continue
            if len(key)==1 and not .70 < tile.shape[1]/tile.shape[0] < 1.50:
                continue
            readings.setdefault(key, []).append((score,text))
        for values in readings.values():
            score,text = max(values)
            single = len(_key(text)) == 1
            if len(values) < 2 or score < (.98 if single else .92):
                if not single or score < .94:
                    continue
                other = 'ch' if model == 'japan' else 'japan'
                check, prob = vision.read(tile, other)
                if prob < .98 or _key(check) != _key(text):
                    continue
            choices.append((score,text,lang if lang!='자동' else scan.lang_of(text, context)))
    return max(choices, default=None)


def _labels(a, proposals, rows, mode):
    # Only tighten a surviving single glyph if the source text agrees.
    # A phrase or a layout-aware box owns its entire original region.
    out = list(rows)
    context = ' '.join(s for _,s,l in rows if l=='일본어')
    for proposal in proposals:
        related = [row for row in out if tx.covered(proposal,row[0]) > .48]
        if related and not (len(related)==1 and type(related[0][0])==tuple and
                            len(related[0][1])==1):
            continue
        rect = _label_rect(a,proposal)
        if not rect or (not related and _covered(rect,out)):
            continue
        match = _label_read(a,rect,mode,context)
        if not match:
            continue
        _,text,lang = match
        if related:
            old = related[0]
            if _key(old[1]) != _key(text) or tx.covered(rect,old[0]) < .90:
                continue
            oldbox = old[0]
            if tx.area(oldbox) <= tx.area(rect)*1.3:
                continue
            out[out.index(old)] = [rect,old[1],old[2]]
        else:
            out.append([rect,text,lang])
    return out


def _join_columns(regions):
    """Rejoin detector cores split at a blank between upright glyphs."""
    merged = []
    for rect in sorted(regions, key=lambda q: q[1]):
        x, y, r, b = rect
        if r-x < 1.32 * (b-y):
            for i, other in enumerate(merged):
                l, t, z, d = other
                unit = min(z-l, r-x)
                if (z-l < 1.32 * (d-t) and abs(x+r-l-z) < .4*unit
                        and -.74*unit < y-d < .12*unit and max(z-l, r-x) < 1.6*unit):
                    merged[i] = tx.bounds([rect, other])
                    break
            else:
                merged.append(rect)
        else:
            merged.append(rect)
    return merged


def recover(pic, proposals, rows, mode, progress):
    """Return all existing rows plus independently confirmed missing lines."""
    import vision

    if mode not in ('자동', '일본어', '중국어', '영어') or min(pic.size) < 8:
        return rows
    a = np.asarray(pic)
    if np.max(np.ptp(a.reshape(-1, 3), axis=0)) < 3:
        return rows
    progress('인식에서 빠진 문구를 원본과 대조하는 중…')
    enhanced = _contrast(a)
    # The detector can miss an entire low-contrast line. An empty first
    # pass must not skip the contrast pass.
    alt = vision._detections(enhanced)
    cores = list(proposals) + alt
    import spaced_type
    rows = spaced_type.recover(a, cores, rows, mode)
    rows = _labels(a, cores, rows, mode)
    raw = [rect for rect in cores if not _covered(rect, rows)]
    if not raw:
        return rows
    result = list(rows)
    context = ' '.join(s for _, s, lang in rows if lang == '일본어')
    candidates = []
    for rect in _join_columns(vision._lines(raw, *pic.size)):
        if _covered(rect, rows):
            continue
        l, t, r, b = rect
        item = _candidate(a[t:b, l:r], enhanced[t:b, l:r], mode, context)
        if item is None:
            continue
        score, s, lang = item
        row = [rect, s, lang]
        if not vision._credit(a, row):
            candidates.append((score, row))
    for _, row in sorted(candidates, key=lambda pair: -pair[0]):
        if not _covered(row[0], result):
            result.append(row)
    return result
