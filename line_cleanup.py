"""Bounded final pass for large glyphs with independent full-line evidence."""
import re
import cv2 as cv
import numpy as np
import text_regions as tx, block_type
from page_evidence import key

def union(q,p):
    return min(q[0],p[0]),min(q[1],p[1]),max(q[2],p[2]),max(q[3],p[3])

def finish(pic,render,rows,observed,family,record):
    if not rows or render.size!=pic.size:return render
    rgb=np.asarray(pic.convert('RGB'))
    output=np.asarray(render.convert('RGB'))
    result=render
    used=[]
    for i,v in enumerate(rows):
        q=tuple(v['box'])
        s=v['source']
        k=key(s)
        t=v['target']
        if v.get('protected') or v['lang']!='일본어' or v.get('pending') or not t or v.get('footer'):continue
        if re.search(r'[©®@]|[A-Za-z0-9０-９]',s):continue
        if not re.fullmatch('[ぁ-ヺ一-鿿ー]{2,22}',k) or not re.search('[가-힣]',t):continue
        if v['kind'] not in {'Speech','Block','tuple','Ink','Display','Label','Note'}:continue
        size=min(pic.size)
        short=min(q[2]-q[0],q[3]-q[1])
        if short<max(30,.085*size) or max(q[2]-q[0],q[3]-q[1])<.36*size:continue
        matches=[tuple(c['box']) for c in observed if c['box'] and key(c['source'])==k and
                 set(c['stages']) & {'layout','reread','block','ground'} and tx.covered(c['box'],q)>.59
                 and tx.covered(q,c['box'])>.42]
        if not matches:continue
        tight=tuple(map(int,np.median(matches,axis=0)))
        u=union(tight,q)
        if tx.area(u)>.26*pic.width*pic.height or tx.area(u)>1.6*tx.area(q):continue
        if u[0]<0 or u[1]<0 or u[2]>pic.width or u[3]>pic.height:continue
        if any(tx.covered(alt,u)>0 for alt in used):continue
        def separate(j,r):
            if j==i:return False
            p=r['box']
            # Some OCR passes include a short suffix twice. It is safe
            # to cover only when the complete, longer reading was confirmed
            # independently, and the short box lies within that reading.
            if (len(matches)>=2 and r['lang']=='일본어' and not r.get('pending') and r['target']
                and not r.get('footer') and not r.get('protected') and tx.covered(p,tight)>.92
                and 0<len(key(r['source']))<=len(k)//3 and k.endswith(key(r['source']))):
                return False
            return tx.covered(p,u)>0
        if any(separate(j,r) for j,r in enumerate(rows)):continue
        # Unchanged Japanese strokes can have a different hue but essentially
        # the same brightness. Include chroma as well as luma edges.
        x,y,b,d=u
        a=rgb[y:d,x:b]
        after=output[y:d,x:b]
        changed=cv.absdiff(a,after).max(2)>12
        same=~changed
        if changed.mean()<.01:continue
        border=np.vstack((a[0],a[-1],a[:,0],a[:,-1]))
        bg=np.median(border,axis=0)
        diff=np.max(np.abs(a.astype('float32')-bg.astype('float32')),axis=2)
        texture=float((diff<61).mean())
        edge=np.logical_or.reduce([cv.Canny(ch,58,125)>0 for ch in cv.split(a)])
        ratio=(edge&same).sum()/max(1,edge.sum())
        ink=diff>67
        retained=(ink&same).sum()/max(1,ink.sum())
        # For textured or non-uniform backgrounds, require corroboration
        # from multiple position readings plus a substantial missing region.
        ext=len(matches)>=2 and tx.area(u)>1.14*tx.area(q) and retained>.045
        reliable=len(matches)>=2 and (texture>.40 or (ratio>.38 and retained>.56))
        dark=float((np.abs(after.astype('float32')-np.median(after.reshape(-1,3),axis=0)).mean(2)>60).mean())
        # Large masks with very little visible lettering may be dark on dark.
        faint=dark<.055 and ink.mean()>.16 and tx.area(u)<.16*pic.width*pic.height and v['kind']=='Block'
        if not (faint or ratio>.27 and retained>.21 and texture>.45 or
                reliable and ratio>.29 and retained>.035 or ext):continue
        if ink.mean()<.015 and ratio<.5:continue
        pair=block_type.palette(a)
        if not pair or max(abs(np.asarray(pair[0])-bg))>85:
            if not (reliable or ext or faint):continue
            tone=np.percentile(a.reshape(-1,3),50,axis=0)
            intensity=float(tone@np.array([.3,.59,.11]))
            contrast=(a.astype('float32')-tone)@np.array([.3,.59,.11])
            dist=(-contrast if intensity>146 else contrast)
            fg=np.median(a[dist>=np.percentile(dist,94)],axis=0)
            if abs((fg-tone)@np.array([.3,.59,.11]))<112:
                fg=np.array([25]*3 if intensity>146 else [255]*3)
            pair=tuple(map(int,tone)),tuple(map(int,fg))
        tile=block_type.fit(a,t,1,family,colors=pair)
        if not tile:continue
        if result is render:result=render.copy()
        result.paste(tile,(x,y))
        used.append(u)
        record(index=i,box=u,retained=round(float(retained),3),edge=round(float(ratio),3))
    return result

def finalize(pic,render,rows,observed,family,terms,record):
    """All inputs are current-page observations, never reference annotations.
    Commit a changed credit only if its complete replacement fits safely."""
    import name_restore
    if not rows or render.size!=pic.size:return render
    result=finish(pic,render,rows,observed,family,record)
    for i,v in enumerate(rows):
        if v.get('protected') or v['lang']!='일본어' or v.get('pending') or v.get('footer'):continue
        t=name_restore.improve(v['source'],v['target'],terms)
        if not t or t==v['target']:continue
        x,y,b,d=map(int,v['box'])
        if min(b-x,d-y)<14 or min(x,y)<0 or b>pic.width or d>pic.height:continue
        if tx.area(v['box'])>.18*pic.width*pic.height:continue
        for j,w in enumerate(rows):
            if j==i or not tx.covered(w['box'],(x,y,b,d)):continue
            l,u,r,o=w['box']
            x,y,b,d=max([(x,y,min(l,b),d),(max(x,r),y,b,d),(x,y,b,min(d,u)),(x,max(y,o),b,d)],key=lambda p:max(0,p[2]-p[0])*max(0,p[3]-p[1]))
            if b<=x or d<=y:break
        if min(b-x,d-y)<14 or (b-x)*(d-y)<.81*tx.area(v['box']):continue
        if v['kind']=='Speech' and d-y>1.5*(b-x):
            # Reflowed Korean can be wider than the original vertical column.
            # Derive the footprint from newly painted ink, then require a flat
            # field underneath it, excluding other text and the drawing.
            extra=round(min((d-y)*.6,(b-x)*2))
            left,right=max(0,x-extra),min(pic.width,b+extra)
            a=np.asarray(pic.crop((left,y,right,d)).convert('RGB'),dtype='int16')
            c=np.asarray(result.crop((left,y,right,d)).convert('RGB'),dtype='int16')
            field=np.median(a.reshape(-1,3),axis=0)
            if np.mean(np.max(abs(a-field),2)<28)<.65:continue
            outside=np.max(abs(c-field),2)>65
            outside&=np.max(abs(a-c),2)>30
            for j,w in enumerate(rows):
                if i==j:continue
                l,u,r,o=w['box']
                if u>=d or o<=y or r<=left or l>=right:continue
                outside[max(u-y,0):min(o,d)-y,max(l-left,0):min(r,right)-left]=False
            ys,xs=np.where(outside)
            if len(ys)<10:continue
            # Centre a replacement within the previously occupied line.
            x0=max(0,min(xs)-4)
            x1=min(right-left,max(xs)+5)
            y0=max(0,min(ys)-4)
            y1=min(d-y,max(ys)+5)
            if x1-x0<b-x or y1-y0<16:continue
            field_mask=np.max(abs(a-field),2)<32
            field_mask[:,x-left:b-left]=True
            if not np.all(field_mask[y0:y1,x0:x1]):continue
            if any(j!=i and tx.covered((left+x0,y+y0,left+x1,y+y1),w['box']) for j,w in enumerate(rows)):continue
            x,b=left+int(x0),left+int(x1)
            y,d=y+int(y0),y+int(y1)
        crop=np.asarray(pic.crop((x,y,b,d)).convert('RGB'))
        colors=block_type.palette(crop)
        if not colors:
            tone=np.median(crop.reshape(-1,3),axis=0)
            colors=tuple(map(int,tone)),((255,255,255) if tone.mean()<133 else (12,12,12))
        tile=block_type.fit(crop,t,1,family,colors=colors)
        if tile is None:continue
        if result is render:result=render.copy()
        result.paste(tile,(x,y))
        record(index=i,box=(x,y,b,d),before=v['target'],after=t)
        v['target']=t
    return result


def apply(pic,render,rows,tr,need,fallback,observed,family,terms,record):
    import row_delivery
    fields=[dict(box=tuple(map(int,q)),source=s,target=t,kind=type(q).__name__,lang=lang,
                 pending=isinstance(t,row_delivery.Pending),footer=i in fallback,
                 protected=i not in need or not t or getattr(q,'display',False))
            for i,((q,s,lang),t) in enumerate(zip(rows,tr))]
    image=finalize(pic,render,fields,observed,family,terms or {},record)
    for i in need:
        if fields[i]['target']!=tr[i]:tr[i]=fields[i]['target']
    return image
