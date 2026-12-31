"""Conservative recovery of repeated, hand-lettered kana on a plain background."""
import re

import cv2 as cv
import numpy as np

from text_regions import Speech, bounds, backdrop


def _islands(rgb,seg,existing):
    # The Japanese block detector can miss a sound word while its pixel head
    # has strong evidence for each stroke. Reuse that map; never run an extra
    # pass over the image or treat the entire block as a removal mask.
    support = (seg>.22).astype(np.uint8)
    for (x,y,r,b),_,_ in existing:
        support[max(0,y-2):b+2,max(0,x-2):r+2] = 0
    gray = cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    ink = support & (gray<232)
    groups = cv.dilate(ink,np.ones((5,5),np.uint8))
    _,labels,stats,_ = cv.connectedComponentsWithStats(groups)
    for idx,(x,y,w,h,_) in enumerate(stats[1:].tolist(),1):
        if not (12<=h<=58 and 9<=w<=58 and .9*w<=h<=2.6*w):
            continue
        roi = np.s_[y:y+h,x:x+w]
        mask = (labels[roi]==idx) & (ink[roi]>0)
        if mask.mean()<.08 or seg[roi][mask].mean()<.72:
            continue
        if np.count_nonzero(gray[roi][mask]<100)<.03*h*w:
            continue
        if np.mean((gray[roi]<190)&~mask)>.05:
            continue
        bg = backdrop(rgb[roi])
        if min(bg)<237 or np.mean(gray[roi][~mask]>235)<.9:
            continue
        # Include only supported pixels. A hair or a panel stroke can be
        # less than a character width away even inside the bounding box.
        box = Speech((x,y,x+w,y+h),mask.astype(np.uint8),bg,min(w,h)*.62)
        box.effect = True
        yield box


def _pairs(items):
    for i,first in enumerate(items):
        l,t,r,b = first
        for second in items[i+1:]:
            x,y,z,d = second
            if not 1<=y-b<=.85*(b-t):
                continue
            if not (.65<(d-y)/(b-t)<1.5 and .65<(z-x)/(r-l)<1.5):
                continue
            if abs(x+z-l-r)>2*max(r-l,z-x):
                continue
            yield first,second


def _clean(rgb,box):
    x,y,r,b = box
    return np.where(box.mask[:,:,None]>0,rgb[y:b,x:r],box.bg)


def _effect_area(rgb,box):
    # The recognition rectangle can intersect line art. Require a smaller
    # contiguous blank corridor centered on the word for the Korean glyphs.
    x,y,r,b = box
    trim = max(1,(b-y)//8)
    room = max(2,(r-x)//8)
    l,t,z,d = max(0,x-room),y+trim,min(rgb.shape[1],r+room),b-trim
    obstacles = cv.cvtColor(rgb[t:d,l:z],cv.COLOR_RGB2GRAY)<230
    obstacles[:,x-l:r-l] &= ~box.mask[trim:-trim].astype(bool)
    center = (x+r)//2-l
    block = obstacles.any(0)
    left = np.flatnonzero(block[:center])
    right = np.flatnonzero(block[center:])
    x0 = int(left[-1])+2 if len(left) else 0
    x1 = center+int(right[0])-1 if len(right) else z-l
    if x1-x0 >= .72*(r-x):
        return (l+x0,t,l+x1,d)


def find(rgb,seg,existing,vertical):
    """Accept only two adjacent identical readings also verified as one pair."""
    if seg is None or seg.shape!=rgb.shape[:2] or not existing or max(seg.shape)>2400:
        return []
    items = sorted(_islands(rgb,seg,existing),key=lambda box:box[1])
    if len(items)>30:
        return []
    rows = []
    seen = set()
    for i,(first,second) in enumerate(_pairs(items)):
        if i>=6:
            break
        if first in seen or second in seen:
            continue
        first.effect_area = _effect_area(rgb,first)
        second.effect_area = _effect_area(rgb,second)
        if not first.effect_area or not second.effect_area:
            continue
        word = vertical(_clean(rgb,first))
        if not re.fullmatch('[ぁ-ゖァ-ヺー]{2,4}',word) or len(set(word))<2:
            continue
        if vertical(_clean(rgb,second))!=word:
            continue
        l,t,r,b = bounds((first,second))
        if vertical(rgb[t:b,l:r])!=word+word:
            continue
        for box in (first,second):
            rows.append([box,word,'일본어'])
            seen.add(box)
    return rows
