"""Recover horizontal and upright strings whose tracking split individual glyphs."""
import re

import cv2 as cv
import numpy as np
import text_regions as tx


def _tracks(cores, vertical):
    # Align centres rather than joining padded rectangles. One pass may
    # return a single box for two glyphs while the other splits them.
    points = []
    for l,t,r,b in cores:
        w,h = r-l,b-t
        if min(w,h) < 4 or not .43 <= w/h <= 2.3:
            continue
        x,y = (l+r)/2,(t+b)/2
        points.append((y if vertical else x, x if vertical else y, max(w,h)))
    groups = []
    for p,c,d in sorted(points, key=lambda z: -z[2]):
        for group in groups:
            if abs(group[0][1]-c) > .46*group[0][2]:
                continue
            if not any(abs(p-a) < .66*size for a,_,size in group):
                group.append((p,c,d))
            break
        else:
            groups.append([(p,c,d)])
    for group in groups:
        if len(group)<3:
            continue
        tracks = []
        for p,c,d in sorted(group):
            if not tracks or p-tracks[-1][-1][0] > 5.8*max(d,tracks[-1][-1][2]):
                tracks.append([])
            tracks[-1].append((p,c,d))
        for track in tracks:
            if len(track)<3:
                continue
            pos,centres,sizes = np.array(track).T
            gaps = np.diff(pos)
            pitch = float(np.median(gaps))
            if not 1.35*np.median(sizes) < pitch < 5.2*np.median(sizes):
                continue
            steps = np.rint(gaps/pitch)
            if steps.min()<1 or steps.max()>2 or max(abs(gaps/pitch-steps))>.19:
                continue
            # Fit all anchors jointly. Do not accumulate a rounding error
            # over a long line or a single missed cell.
            index = np.r_[0,np.cumsum(steps)]
            pitch,base = np.polyfit(index,pos,1)
            if np.max(abs(base+pitch*index-pos)) > .14*pitch:
                continue
            yield np.median(centres),base,pitch,int(index[-1])+1


def _cell(a, x, y, pitch):
    h,w = a.shape[:2]
    size = int(pitch*.49)
    x,y = round(x),round(y)
    if min(x,y,w-x,h-y)<size or size<6:
        return
    tile = a[y-size:y+size,x-size:x+size]
    bg = tx.backdrop(tile)
    delta = tx.distance(tile,bg)
    peak = np.percentile(delta,98)
    if peak < 8:
        return
    edges = np.concatenate((delta[0],delta[-1],delta[:,0],delta[:,-1]))
    if np.mean(edges<max(3,.15*peak)) < .98:
        return
    mask = delta > .35*peak
    l,t,u,v = cv.boundingRect(mask.astype('uint8'))
    if min(u,v)<.18*pitch or max(u,v)>.91*pitch or not .23<=u/v<=2.75:
        return
    if max(abs(l+u/2-size),abs(t+v/2-size))>.21*pitch:
        return
    if not .05<mask.sum()/(u*v)<.72:
        return
    color = np.median(tile[delta >= .8*peak],axis=0)
    rect = (x-size+l,y-size+t,x-size+l+u,y-size+t+v)
    return rect,bg.astype(float),color


def _read(a, cells, mode):
    import vision
    rects = [q[0] for q in cells]
    side = max(max(r-x,b-y) for x,y,r,b in rects)
    ink = np.full((side,len(cells)*side),255,np.uint8)
    for j,((l,t,r,b),bg,fg) in enumerate(cells):
        x = j*side + (side-r+l)//2
        y = (side-b+t)//2
        delta = tx.distance(a[t:b,l:r],bg)
        ink[y:y+b-t,x:x+r-l] = 255 - np.minimum(255,delta.astype(float)*255/max(1,max(abs(fg-bg))))
    pad = max(1,round(side*.10))
    compact = cv.cvtColor(np.pad(ink,pad,constant_values=255),cv.COLOR_GRAY2RGB)
    rect = tx.expand(tx.bounds(rects),pad+1,a.shape)
    if mode=='자동':
        models = ('japan','ch')
    else:
        models = ('ch',) if mode=='중국어' else ('japan',)
    choices = []
    for model in models:
        s,prob = vision.read(compact,model)
        s = ''.join(s.split())
        if prob<.92 or len(s)!=len(cells) or not re.fullmatch('[ぁ-ヺー一-鿿]+',s):
            continue
        choices.append((prob,s,model))
    if choices:
        _,s,model = max(choices)
        return [rect,s,'중국어' if model=='ch' else '일본어']


def recover(a,cores,rows,mode):
    if mode not in ('자동','일본어','중국어'):
        return rows
    result=list(rows)
    for vertical in (True,False):
        for center,start,pitch,n in _tracks(cores,vertical):
            def at(j):
                pos = start+j*pitch
                return _cell(a,center,pos,pitch) if vertical else _cell(a,pos,center,pitch)
            cells=[at(i) for i in range(n)]
            if any(cell is None for cell in cells):
                continue
            def same(cell):
                return (cell is not None and max(abs(cell[1]-cells[0][1]))<9
                        and max(abs(cell[2]-cells[0][2]))<26)
            if not all(same(cell) for cell in cells):
                continue
            for j in (-1,n):
                edge=at(j)
                if same(edge):
                    if j<0:
                        cells.insert(0,edge)
                    else:
                        cells.append(edge)
            rect=tx.bounds([cell[0] for cell in cells])
            hits=[row for row in result if tx.covered(row[0],rect)>.1 or tx.covered(rect,row[0])>.1]
            # The comic detector can pick up just a pair of characters on a
            # plain panel. Accept that fragment only if the complete compact
            # reading contains it exactly, and no custom layout is lost.
            def fragment(box):
                return (vertical and isinstance(box,tx.Speech) and
                        not any(getattr(box,k,False) for k in ('effect','packed_type','handwritten'))
                        and box[2]-box[0]<pitch)
            if any((type(box)!=tuple and not getattr(box,'column',False) and not fragment(box)) or
                   len(s)>len(cells) or re.search('[A-Za-z0-9]',s)
                   for box,s,_ in hits):
                continue
            if len(hits)==1 and len(hits[0][1])==len(cells):
                continue
            # Do not absorb a neighbouring word which only touches this
            # track, or turn fragments of a larger custom layout into a row.
            span=tx.expand(rect, .28*pitch, a.shape)
            if any(tx.covered(row[0],span)<.68 for row in hits):
                continue
            line=_read(a,cells,mode)
            if line and all(not fragment(box) or s in line[1] for box,s,_ in hits):
                result=[row for row in result if row not in hits]+[line]
    return result
