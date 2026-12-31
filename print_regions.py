"""Group decorative marks and isolate large flat-colour poster lettering."""
import re

import cv2 as cv
import numpy as np

import handwriting
from text_regions import backdrop, distance, bounds


class Logo(tuple):
    """Original art bounds, plus component regions and optional recognized captions."""

    def __new__(cls, parts, title='', subtitle=''):
        logo = super().__new__(cls, bounds(parts))
        logo.parts = tuple(parts)
        logo.title = title
        logo.subtitle = subtitle
        logo.prefix = ''
        logo.prefix_box = None
        logo.split = None
        return logo


class PrintRows(list):
    def __init__(self):
        super().__init__()
        self.logos = []


def _runs(active):
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _mark(rgb, main, regions, read, vertical):
    x, y, r, b = main
    w, h = r - x, b - y
    if h < 16 or not 1.7 * h < w < 9 * h:
        return
    notes, subs = [], []
    for box in regions:
        l, t, z, d = box
        if min(z, r) - max(x, l) < .9 * (z - l) or d - t > .65 * h:
            continue
        if abs(t - y) < h * .3 and z - l < .22 * w:
            notes.append(box)
        elif (b - .32 * h < t < b + .18 * h and .4 * w < z - l < .88 * w
              and abs(l + z - x - r) < .3 * w):
            subs.append(box)
    cropped=not subs
    if cropped:
        if not notes or b<rgb.shape[0]-.25*h:return
        subs=[(x,b,r,b)]
    # Require a centered subline and two distinctly coloured wordmarks.
    # Monochrome footnotes and aligned ordinary text are left alone.
    sub = min(subs, key=lambda s: abs(s[0] + s[2] - x - r))
    body = rgb[y:sub[1], x:r]
    bg = backdrop(body)
    contrast = distance(body, bg)
    ink = contrast > 42
    if (contrast < 15).mean() < .42 or not .055 < ink.mean() < .52:
        return
    bands = []
    for side in (slice(None, w // 3), slice(w * 2 // 3, None)):
        pixels = body[:, side][ink[:, side]]
        if len(pixels) < h * w * .01:
            return
        # Thin and antialiased strokes can be mostly pale edge pixels.
        # Compare the cores rather than averaging them with the background.
        strength = contrast[:, side][ink[:, side]]
        bands.append(np.median(pixels[strength>=np.median(strength)],axis=0))
    mono=max(np.ptp(band) for band in bands)<35
    if np.linalg.norm(bands[0]-bands[1])<86 or (mono and (not notes or cropped)):return
    if not re.search('[ぁ-ゖァ-ヺ]', read(body, 'japan')[0]):
        return
    logo = Logo([main, *sorted(notes), sub])
    # Look for a change of ink colour inside the main line. The adjoining
    # slogan is outside this group and should be recognized independently.
    chromatic = np.ptp(body, axis=2) > 35
    if mono:
        mid=(bands[0].mean()+bands[1].mean())/2
        chromatic=body.mean(axis=2)>mid if bands[1].mean()>bands[0].mean() else body.mean(axis=2)<mid
    mass = (ink & ~chromatic).sum(0) - (ink & chromatic).sum(0)
    split = int(np.abs(np.cumsum(mass)).argmax())
    if .17*w < split < .83*w:
        logo.split = split / w
        left, right = body[:, :split], body[:, split:]
        first = _confirmed(left, read, vertical)
        second = _confirmed(right, read, vertical)
        if first and second:
            logo.title = first + second
            _heading(logo, left, bg, read, vertical)
    l, t, z, d = sub
    if not logo.prefix_box and len(notes)>=2:
        # The detector often sees a spaced heading as individual glyphs.
        # Its vertical projection can be contaminated by a textured edge.
        left,top,right,bottom=bounds(notes)
        heights=[d-t for l,t,z,d in notes]
        midpoints=[(t+d)/2 for l,t,z,d in notes]
        if (max(midpoints)-min(midpoints)<.45*np.median(heights)
                and right-left>2*(bottom-top) and (bottom-top)<.46*h):
            roi=contrast[max(0,top-y):bottom-y,max(0,left-x):right-x]
            active=_runs((roi>80).mean(1)>.045)
            if active:
                start,end=max(active,key=lambda s:s[1]-s[0])
                if end-start>=4:
                    logo.prefix_box=(max(x,left),max(y,top)+start,min(r,right),max(y,top)+end)
    if cropped and not logo.title:return
    if not cropped:logo.subtitle = _confirmed(rgb[t:d, l:z], read, vertical)
    logo.uncertain=mono or cropped or not logo.title
    return logo


def _padded(crop, pad, bg):
    return cv.copyMakeBorder(crop, pad, pad, pad, pad, cv.BORDER_CONSTANT,
                             value=tuple(map(float, bg)))


def _heading(logo, side, bg, read, vertical):
    """Read spaced-out small print above a larger wordmark, if present."""
    ink = distance(side, bg) > 50
    spans = _runs(ink.mean(1) > .012)
    if len(spans) != 2:
        return
    (a, b), (c, d) = spans
    h = b - a
    if not 4 <= h <= .56 * (d - c):
        return
    cols = _runs(ink[a:b].any(0))
    if not 2 <= len(cols) <= 14 or cols[-1][1] - cols[0][0] < 2*h:
        return
    x, y = logo.parts[0][:2]
    logo.prefix_box = (x + cols[0][0], y + a, x + cols[-1][1], y + b)
    if h < 8:
        return
    # The text recognizer may misread whitespace as extra characters. Keep
    # modest gaps in one view, then cross-check against the original spacing.
    groups = []
    prev = cols[0][0]
    for l, r in cols:
        groups.append(side[a:b, max(prev, l-round(.25*h)):r])
        prev = r
    compact = np.concatenate(groups, axis=1)
    original = side[a:b, cols[0][0]:cols[-1][1]]
    def enlarged(patch, stretch=1.):
        padded = _padded(patch, round(.20*h), bg)
        return cv.resize(padded, None, fx=4*stretch, fy=4, interpolation=cv.INTER_CUBIC)
    view = enlarged(compact)
    independent = vertical(view)
    if not re.fullmatch(r'[一-鿿ぁ-ヿ]{2,14}',independent):
        return
    for lang, patch in [('japan',view), ('ch',enlarged(original,1.25))]:
        text, score = read(patch, lang)
        if text == independent and score >= .78:
            logo.prefix = independent
            return


def _normalize(diff):
    scale = 255. / max(1, np.percentile(diff, 95))
    gray = 255 - np.clip(diff * scale, 0, 255).astype('uint8')
    return cv.cvtColor(gray, cv.COLOR_GRAY2RGB)


def _confirmed(crop, read, vertical):
    # Only expose a transcription to callers if two recognizers agree.
    # Decorative symbols and tiny superscript labels can still be absent.
    ink = distance(crop, backdrop(crop)) > 50
    cols = np.flatnonzero(ink.any(0))
    if not len(cols):
        return ''
    rows = _runs(ink[:, cols[0]:cols[-1]+1].mean(1) > .012)
    if not rows:
        return ''
    top, bottom = max(rows, key=lambda s: s[1] - s[0])
    pad = max(1, round(.11 * (bottom - top)))
    roi = crop[max(top-pad, 0):bottom+pad, max(0, cols[0]-pad):cols[-1]+pad+1]
    if bottom - top < 9 or roi.shape[1] < 1.4 * roi.shape[0]:
        return ''
    def check(view):
        raw = read(view, 'japan')
        alt = read(_normalize(distance(view, backdrop(view))), 'japan')
        candidates = [t for t,s in sorted((raw,alt),key=lambda item:-item[1])
                      if s >= .82 and re.search('[ぁ-ヿ一-鿿]',t)]
        if not candidates:
            return ''
        independent = vertical(view)
        for text in candidates:
            if re.sub(r'\W', '', text) == re.sub(r'\W', '', independent):
                if re.fullmatch(r'\W.+\W', independent):
                    return independent
                return text
        return ''
    result = check(roi) if roi.shape[0] >= 15 else ''
    if result or bottom-top > 64:
        return result
    # Two independent OCR engines must still agree after enlarging the
    # tight ink row. Avoid reintroducing a small label immediately above.
    tight = crop[top:bottom, cols[0]:cols[-1]+1]
    for scale,margin in ((3,.18),(4,.20)):
        padded = _padded(tight,round(margin*(bottom-top)),backdrop(crop))
        result = check(cv.resize(padded,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC))
        if result:
            return result
    return ''


def _flat_line(rgb, box):
    x, y, r, b = box
    h, w = b - y, r - x
    if h < 10 or w < 1.95 * h:
        return
    crop = rgb[y:b, x:r]
    bg = backdrop(crop)
    contrast = distance(crop, bg)
    if (contrast < 12).mean() < .38:
        return
    # Work on the band nearest the detection centre. Thick recognition
    # padding can overlap a different heading and the adjacent illustration.
    ink = contrast > 26
    spans = _runs((ink.mean(1) > .025) & (ink.mean(1) < .85))
    if not spans:
        return
    top, bottom = max(spans, key=lambda s: s[1] - s[0] - .3 * abs(s[0] + s[1] - h))
    size = bottom - top
    if size < max(6, h * .32) or not top < h / 2 < bottom:
        return
    band = ink[top:bottom]
    cols = np.flatnonzero(band.sum(0) >= max(1, size * .045))
    if not len(cols) or cols[-1] - cols[0] < .6 * w:
        return
    left, right = int(cols[0]), int(cols[-1]) + 1
    fg = crop[top:bottom][band]
    # Leave multicolour footnotes on paper to small_print's inline-highlights
    # and reference-mark handling. Median RGB can be misleading for mixtures.
    if np.ptp(bg) < 24 and (np.ptp(fg, axis=1) >= 24).mean() < .78:
        return
    pad = max(2, int(.15 * size))
    l, t = max(0, left - pad), max(0, top - pad)
    z, d = min(w, right + pad), min(h, bottom + pad)
    return (x+l, y+t, x+z, y+d), contrast[t:d, l:z]


def _printed(rgb, box, mode, read, vertical):
    refined = _flat_line(rgb, box)
    if not refined:
        return
    (x, y, r, b), contrast = refined
    if r - x > 10 * (b - y) and b - y <= 36:
        # Preserve the wider detector margins for fine mixed-script print.
        # Interpolation before the recognizer resizes can retain thin strokes.
        l, t, z, d = box
        crop = rgb[t:d, l:z]
        enlarged = cv.resize(crop, None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)
        text, score = read(enlarged, 'japan')
    else:
        box = (x, y, r, b)
        crop = rgb[y:b, x:r]
        text, score = read(_normalize(contrast), 'japan')
        if score < .90 or not re.search('[ぁ-ゖァ-ヺ]', text):
            text, score = max(((text, score), read(crop, 'japan')), key=lambda o: o[1])
    if score > .84 and re.search('[ぁ-ゖァ-ヺ]', text):
        if score < .975:
            text, _, _ = handwriting.refine(crop, text, score, mode, read, vertical)
        return [box, text, '일본어']


def prepare(rgb, regions, mode, read, vertical):
    """Return unhandled regions and ready OCR rows. Keep .logos as source art."""
    rows = PrintRows()
    if mode not in ('자동', '일본어') or len(regions) > 160:
        return regions, rows
    excluded = set()
    for box in regions:
        if box in excluded:
            continue
        mark = _mark(rgb, box, regions, read, vertical)
        if mark:
            rows.logos.append(mark)
            excluded.update(mark.parts)
    remaining = []
    for box in regions:
        if box in excluded:
            continue
        row = _printed(rgb, box, mode, read, vertical)
        if row:
            rows.append(row)
        else:
            remaining.append(box)
    return remaining, rows

