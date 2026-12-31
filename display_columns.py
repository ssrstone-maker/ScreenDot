"""Recover repeated, outlined display columns printed on a common solid stock."""
import cv2 as cv
import numpy as np
import re
from PIL import Image

def columns(pic,rows):
    import press_ink
    if max(pic.size)>3000:return
    anchors=[q for q,s,lang in rows if lang=='일본어' and q[2]-q[0]>max(48,pic.width*.095)
             and q[3]-q[1]>1.8*(q[2]-q[0]) and 2<=len(s)<=14]
    if len(anchors)<2:return
    data=np.asarray(pic)
    pixels=data.reshape(-1,3)
    bins=press_ink.quantize(pixels)
    main=np.bincount(bins).argmax()
    bg=np.median(pixels[bins==main],0)
    if np.ptp(bg)<62:return
    dist=abs(data-bg).max(2)
    if (dist<38).mean()<.21:return
    w=int(np.median([r-x for x,y,r,b in anchors]))
    near=np.uint8(dist>76)
    # Only thick strokes, so that adjacent credits cannot join a heading.
    radius=max(5,(w//17)|1)
    main=cv.morphologyEx(near,cv.MORPH_OPEN,np.ones((radius,radius),np.uint8))
    for q in anchors:
        if not main[q[1]:q[3],q[0]:q[2]].size:return
    top=int(np.median([q[1] for q in anchors]))
    if max(abs(q[1]-top) for q in anchors)>.38*w:return
    y1=max(0,top-w//4)
    y2=min(pic.height,top+w//2)
    if y1>=y2:return
    start=y1+int(np.argmin(main[y1:y2].mean(1)))
    if main[start].mean()>.19:return
    signal=main[start:min(pic.height,start+2*w)].mean(0)
    active=np.uint8(signal>.135)[None,:]
    active=cv.morphologyEx(active,cv.MORPH_CLOSE,np.ones((1,radius),np.uint8))[0]
    groups=[]
    for l,r in np.flatnonzero(np.diff(np.r_[False,active>0,False])).reshape(-1,2).tolist():
        if not .56*w<r-l<1.52*w:continue
        strip=main[start:,l:r].mean(1)>.057
        ys=np.flatnonzero(strip)
        if not len(ys) or ys[0]>w*.48:continue
        end=np.flatnonzero(np.diff(ys)>.36*w)
        b=start+int(ys[end[0] if end.size else -1])+1
        y=start+int(ys[0])
        if b-y<1.7*w:continue
        left=max(0,l-w//4)
        cover=main[y:b,left:min(pic.width,r+w//4)].mean(0)
        extend=np.flatnonzero(cover>.029)
        if extend.size:
            l,r=left+int(extend[0]),left+int(extend[-1])+1
        raw=data[y:b,l:r]
        border=(raw.min(2)>219)
        fg=(dist[y:b,l:r]>113)&~border
        swatch=raw[fg]
        if not (.16<fg.mean()<.75 and .03<border.mean()<.36 and len(swatch)>500):continue
        c=np.median(swatch,0)
        if np.max(abs(c-bg))<115 or np.ptp(c)<64:continue
        bands=[]
        for row,mask in zip(np.array_split(raw,12),np.array_split(fg,12)):
            if mask.sum()<16:break
            bands.append(np.median(row[mask],0))
        if len(bands)<12 or np.max(abs(np.diff(bands,axis=0)))>68:continue
        groups.append(((l,y,r,b),np.array(bands),bg))
    if len(groups)<2:return
    for q,tones,bg in groups:
        if any(p!=q and abs(p[1]-q[1])<w*.32 and np.max(abs(tones[:4]-other[:4]))<60
               for p,other,_ in groups):
            yield q,tones,bg

def reconcile(pic,rows,progress,cancel):
    import poster_map as pm,coverage_log,vision
    if not rows:return rows
    out=list(rows)
    found=list(columns(pic,rows))
    if not found:return rows
    # Use a rotated line reading for the missing member only when at
    # least two neighbours independently confirm the same reading order.
    votes={}
    aligned=set()
    for q,_,_ in found:
        if cancel():return rows
        if not (vision.OCR/'japan_PP-OCRv4_rec_infer.onnx').is_file():break
        try:
            s,score=vision.read(np.rot90(np.asarray(pic.crop(q)),1).copy(),'japan')
        except (OSError,RuntimeError,cv.error):continue
        if score<.79 or not re.fullmatch('[ぁ-ヿ一-鿿ー々]{2,14}',s):continue
        votes[q]=s
        if any(pm.overlap(q,p)>.54*pm.area(q) and pm.key(t)==pm.key(s) for p,t,_ in rows):
            aligned.add(q)
    for q,tones,bg in found:
        if cancel():return rows
        x,y,r,b=q
        matched=[i for i,(box,_,lang) in enumerate(out)
                 if pm.overlap(q,box)>.56*pm.area(box) and pm.overlap(q,box)>.34*pm.area(q)]
        if len(matched)>1:continue
        i=matched[0] if matched else None
        if any(j!=i and pm.overlap(q,p)>.16*pm.area(p) for j,(p,_,_) in enumerate(out)):continue
        if i is not None:
            if out[i][2]!='일본어' or not re.search('[ぁ-ヿ一-鿿]',out[i][1]):continue
            s=out[i][1]
        else:
            s=votes.get(q) if len(aligned)>=2 else None
            if not s:s=pm.crop_read(pic,q,progress)
            if not re.fullmatch('[ぁ-ヿ一-鿿ー々]{2,14}',s) or not .46<len(s)*(r-x)/(b-y)<1.82:continue
        a=pm.PrintBox(q)
        a.tones=tones
        a.stock=bg
        if i is None:out.append((a,s,'일본어'))
        else:out[i]=(a,s,'일본어')
        coverage_log.event('display_column',box=q,source=s,recovered=i is None)
    return out

def paint(pic,box,a,ts,others):
    import press_ink
    x,y,r,b=box
    pad=max(4,(r-x)//23)
    q=(max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad))
    data=np.asarray(pic.crop(q))
    mask=np.uint8(np.max(abs(data-box.stock),2)>50)
    mask=cv.dilate(mask,np.ones((3,3),np.uint8))
    # Keep other credits and decorations outside the column.
    for l,t,u,v in others:
        if ts.overlap(q,(l,t,u,v)):
            mask[max(0,t-q[1]):v-q[1],max(0,l-q[0]):u-q[0]]=0
    mask[:max(0,y-q[1]-3)]=0
    style=dict(a,ink=press_ink.css(box.tones[0]),outline='#FFFFFF',bold=True,dense=True,
               vertical=True,one_column=True,role='title')
    layer=ts.fit_layer(style,r-x,b-y)
    rgba=np.array(layer)
    fill=rgba[:,:,:3].min(2)<215
    colors=np.array([np.interp(np.linspace(0,11,layer.height),np.arange(12),tone)
                     for tone in box.tones.T]).T
    rgba[:,:,:3]=np.where(fill[:,:,None],colors[:,None,:],rgba[:,:,:3])
    tile=data.copy()
    tile[mask>0]=np.uint8(box.stock)
    panel=Image.fromarray(tile)
    letters=Image.fromarray(rgba)
    panel.paste(letters,(x-q[0]+(r-x-layer.width)//2,y-q[1]+(b-y-layer.height)//2),letters)
    alpha=Image.new('L',panel.size,255)
    for l,t,u,v in others:
        if ts.overlap(q,(l,t,u,v)):
            alpha.paste(0,(max(0,l-q[0]),max(0,t-q[1]),min(panel.width,u-q[0]),min(panel.height,v-q[1])))
    return q,panel,alpha
