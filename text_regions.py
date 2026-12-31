"""Separate Japanese reading order, cleanup and text placement from OCR padding."""
import math
import re

import cv2 as cv
import numpy as np


class Speech(tuple):
    """An ink bounding box with a local, border-safe mask (kept in the OCR cache)."""

    def __new__(cls, box, mask, bg, pitch):
        obj = super().__new__(cls, box)
        obj.mask = mask
        obj.bg = bg
        obj.pitch = pitch
        return obj


def area(rect):
    return (rect[2]-rect[0])*(rect[3]-rect[1])


def covered(rect, other):
    l,t,r,b = rect
    x,y,u,v = other
    return max(0,min(r,u)-max(l,x))*max(0,min(b,v)-max(t,y))/max(area(rect),1)


def expand(box, amount, shape):
    l,t,r,b = box
    return (max(0,math.floor(l-amount)),max(0,math.floor(t-amount)),
            min(shape[1],math.ceil(r+amount)),min(shape[0],math.ceil(b+amount)))


def bounds(items):
    left,top,right,bottom = zip(*items)
    return min(left),min(top),max(right),max(bottom)


def short_side(rect):
    return min(rect[2]-rect[0],rect[3]-rect[1])


def _clusters(raw):
    # Work on the detector cores. The expanded recognition boxes can span
    # several columns, or swallow a thin panel rule and the following row.
    groups = []
    for rect in raw:
        l,t,r,b = rect
        if r-l>5.6*(b-t) or short_side(rect)<2:
            continue
        group = [rect]
        for i in range(len(groups)-1,-1,-1):
            for other in groups[i]:
                x,y,u,v = other
                dx,dy = max(l-u,x-r),max(t-v,y-b)
                unit = min(short_side(rect),short_side(other))
                if (dx<2.45*unit and dy<0 and min(b-t,v-y)>1.35*max(0,dx)) or (
                        dy<1.5*unit and dx<-.2*min(r-l,u-x)):
                    group.extend(groups.pop(i))
                    break
        groups.append(group)
    for g in groups:
        x,y,r,b = bounds(g)
        tall = any(d-t>2.1*(z-l) for l,t,z,d in g)
        stacked = len(g)>=3 and b-y>1.28*(r-x) and sum(
            1 for a in g if a[2]-a[0]>3.5*(a[3]-a[1]))<=len(g)*.55
        if (tall or stacked) and b-y>=1.02*(r-x) and b-y>=18:
            yield g, tall


def backdrop(crop):
    # A uniform surround is often interrupted by black frame lines. Choose
    # the strongest colour peak instead of averaging across a hard edge.
    h,w = crop.shape[:2]
    band = max(1,min(h,w)//9)
    edges = np.concatenate([a.reshape(-1,3) for a in
        (crop[:band],crop[-band:],crop[:,:band],crop[:,-band:])])
    sample = edges[::max(1,len(edges)//10000)]
    bins = sample.astype(np.int32)//16 @ np.array([256,16,1],np.int32)
    peak = np.bincount(bins).argmax()
    return np.median(sample[bins==peak],axis=0).astype(np.uint8)


def distance(crop,bg):
    return np.max(cv.absdiff(crop,tuple(map(float,bg))),axis=2)


def _speech_ink(rgb, seed, pitch, precise=False):
    # Label outside the proposal too. A panel rule passing through the ROI
    # will continue into the guard band, whereas ink should terminate inside.
    x,y,r,b = expand(seed,max(5,.92*pitch),rgb.shape)
    roi = rgb[y:b,x:r]
    bg = backdrop(roi)
    if np.ptp(bg)>27 and pitch>=12:
        x,y,r,b = expand(seed,max(5,1.18*pitch),rgb.shape)
        roi=rgb[y:b,x:r]
    diff = distance(roi,bg)
    peak = np.percentile(diff,96)
    cutoff = max(20,min(85,peak*.29))
    # A second flat colour can touch glyphs in reverse-video captions.
    # Isolate the high-contrast core before growing edges into that colour.
    if peak>96 and pitch>=12 and np.ptp(bg)>27:
        cutoff=peak*.55
    # A downsampled detector may start inside the first vertical character.
    # Inspect more context beyond a low-contrast cut before rejecting every
    # connected component that reaches that edge. Keep the original colour
    # estimate, horizontal extent and centre constraints.
    if peak<148 and seed[3]-seed[1]>2*pitch:
        left=max(0,int(seed[0]-x-.3*pitch))
        right=min(r-x,math.ceil(seed[2]-x+.3*pitch))
        pad=math.ceil(1.1*pitch)
        top=np.count_nonzero(diff[0,left:right]>cutoff)>.18*pitch
        end=np.count_nonzero(diff[-1,left:right]>cutoff)>.18*pitch
        if top or end:
            if top:y=max(0,y-pad)
            if end:b=min(rgb.shape[0],b+pad)
            roi=rgb[y:b,x:r]
            diff=distance(roi,bg)
    count,labels,stats,_ = cv.connectedComponentsWithStats((diff>cutoff).astype(np.uint8))
    keep = np.zeros(count,np.uint8)
    fused = []
    l,t,z,d = seed
    for i,(a,c,w,h,n) in enumerate(stats[1:].tolist(),1):
        if n<max(1,pitch*pitch*.0011):
            continue
        if n<=4 and diff[c:c+h,a:a+w].max()<peak*.5:
            continue
        if (w>pitch*1.18 and w>6*h) or (h>pitch*1.4 and h>6*w):
            continue
        if ((a==0 and x>0) or (c==0 and y>0) or
                (a+w==r-x and r<rgb.shape[1]) or (c+h==b-y and b<rgb.shape[0])):
            continue
        cx,cy = x+a+w*.5,y+c+h*.5
        if precise and not (l-.12*pitch<=cx<=z+.12*pitch and t-.10*pitch<=cy<=d+.10*pitch):
            continue
        if l-.36*pitch<=cx<=z+.36*pitch and t-.43*pitch<=cy<=d+(.99 if cutoff>85 else .76)*pitch:
            if max(w,h)<=2.85*pitch:
                keep[i] = 1
            elif (.48*pitch<=w<=1.36*pitch and h<=d-t+pitch and
                  .12<n/(w*h)<.78 and peak<148):
                fused.append(i)
    # Blur may connect several characters in a single column. Establish that
    # it continues between similarly coloured glyphs in the same column. Never
    # admit rules, open components, or long isolated strokes on size alone.
    for i in fused:
        a,c,w,h,n=stats[i]
        support=[]
        for j in np.flatnonzero(keep):
            u,v,s,f,m=stats[j]
            if .44*pitch<=s<=1.4*pitch and abs(u+s/2-a-w/2)<.36*pitch:
                if -.16*pitch<=max(c-v-f,v-c-h)<=.64*pitch:support.append(j)
        if not any(stats[j,1]<c for j in support) or not any(stats[j,1]>c for j in support):continue
        tone=np.median(roi[labels==i],axis=0)
        if all(np.max(abs(tone-np.median(roi[labels==j],axis=0)))<27 for j in support):
            keep[i]=1
    mask = keep[labels]
    if not mask.any():
        return
    # Grow into antialiased edges, leaving neighbouring art and rules intact.
    pad = min(4,max(1,round(pitch*.052)))
    grow = cv.dilate(mask,np.ones((pad*2+1,)*2,np.uint8))
    nearby = cv.dilate(((diff>cutoff)&(mask==0)).astype(np.uint8),np.ones((3,3),np.uint8))
    grow[(nearby>0)&(mask==0)] = 0
    a,c,w,h = cv.boundingRect(grow)
    if h < .58*(d-t) or w < .53*(z-l) or mask.sum()<.035*w*h:
        return
    box = (x+a,y+c,x+a+w,y+c+h)
    return Speech(box,grow[c:c+h,a:a+w].copy(),bg,pitch)


def _suggest(rgb, raw, session, progress):
    fast = list(_clusters(raw))
    # A crop can arrive as a stack of horizontal fragments rather than
    # columns. Use the second detector only for ambiguous geometry.
    ambiguous = any(not tall or any(short_side(s)>.32*(bounds(g)[3]-bounds(g)[1])
                                       or s[2]-s[0]>s[3]-s[1] for s in g)
                    for g,tall in fast)
    hints,seg = [],None
    candidates = []
    if ambiguous:
        progress('세로 대사의 범위를 확인하는 중…')
        try:
            from comic_regions import proposals, split_bubbles
            hints,seg = proposals(rgb,session)
            hints = [part for box in hints for part in split_bubbles(rgb,box)]
        except (ImportError,OSError,RuntimeError,ValueError):
            pass
    for box in hints:
        matches = [s for s in raw if covered(s,box)>.45]
        if matches and box[3]-box[1] >= 1.1*(box[2]-box[0]):
            candidates.append((box,matches,True,True))
    for g,tall in fast:
        candidates.append((bounds(g),g,tall,False))
    return candidates,seg


def speech_rows(rgb, raw, session, recognize, progress, mode):
    if mode not in ('자동','일본어') or not raw or len(raw)>220:
        return []
    rows = []
    candidates,seg = _suggest(rgb,raw,session,progress)
    for seed,cores,confident,precise in candidates:
        if any(covered(seed,other)>.45 or covered(other,seed)>.45 for other,_,_ in rows):
            continue
        pitch = max(6,min((seed[3]-seed[1])*.48,
                          2.06*float(np.median([short_side(s) for s in cores]))))
        box = _speech_ink(rgb,seed,pitch,precise)
        if box is None or box[3]-box[1]<box[2]-box[0]:
            continue
        if any(covered(box,other)>.25 or covered(other,box)>.25 for other,_,_ in rows):
            continue
        progress(f'세로 대사 읽는 중   {len(rows)+1}')
        x,y,r,b = box
        # Mask all non-letters out of the recognition crop. This also
        # prevents a nearby curved boundary from being decoded as a kana.
        crop = np.where(box.mask[:,:,None]>0,rgb[y:b,x:r],box.bg)
        pad = max(1,round(pitch*.07))
        crop = cv.copyMakeBorder(crop,pad,pad,pad,pad,cv.BORDER_CONSTANT,value=box.bg.tolist())
        text = recognize(crop)
        if pitch<=32 and r-x>=pitch*2.4 and re.search('[バビブベボ]',text):
            # Tiny kana differ by fractions of a pixel. Re-read a thresholded
            # high-resolution crop for ambiguous handakuten/dakuten.
            larger=cv.resize(crop,None,fx=3,fy=3,interpolation=cv.INTER_CUBIC)
            _,binary=cv.threshold(cv.cvtColor(larger,cv.COLOR_RGB2GRAY),0,255,
                                  cv.THRESH_BINARY|cv.THRESH_OTSU)
            alt=recognize(cv.cvtColor(binary,cv.COLOR_GRAY2RGB))
            if len(alt)==len(text):
                text=''.join(b if a in 'バビブベボ' and ord(b)==ord(a)+1 else a
                             for a,b in zip(text,alt))
        import pen_dialogue
        text=pen_dialogue.review(rgb,box,text,progress)
        letters = re.findall('[ぁ-ゖァ-ヺ一-鿿]',text)
        if len(letters)<2 or (mode=='자동' and not re.search('[ぁ-ゖァ-ヺ]',text)):
            continue
        if not confident and len(letters)<4:
            continue
        if re.search(r'(.{2,4})\1{3,}',text):
            continue
        rows.append([box,text,'일본어'])
    if seg is not None and rows:
        import sound_words
        rows.extend(sound_words.find(rgb,seg,rows,recognize))
    return rows
