"""Place remaining translated strings without overwriting other owned regions."""
import re
import numpy as np
import cv2 as cv
from PIL import Image
import api_typeset as ts

def sample(tile):
    data=np.asarray(tile)
    # Use the contrast of thin strokes against the local paper, even if
    # that paper is considerably brighter in just one half of the line.
    gray=cv.cvtColor(data,cv.COLOR_RGB2GRAY)
    k=min(19,max(3,round(min(tile.size)*.39)|1))
    kernel=np.ones((k,k),np.uint8)
    black=cv.morphologyEx(gray,cv.MORPH_BLACKHAT,kernel)
    white=cv.morphologyEx(gray,cv.MORPH_TOPHAT,kernel)
    lo,hi=np.percentile(gray,[5,95])
    paper=np.median(np.concatenate([gray[0],gray[-1],gray[:,0],gray[:,-1]]))
    dark=(black>46).sum()>(white>46).sum() if abs(paper-(lo+hi)/2)<.19*(hi-lo) else paper>(hi+lo)/2
    contrast=black if dark else white
    select=(contrast>max(31,np.percentile(contrast,87)*.62))
    if select.any():color=np.median(data[select],0)
    else:color=np.full(3,22 if dark else 247)
    if np.ptp(color)<55:
        color=np.minimum(color,56) if dark else np.maximum(color,218)
    return '#'+bytes(np.uint8(color)).hex(),contrast

def last(pic,image,rows,tr,active,fallback):
    import row_delivery
    if not fallback or not active:return image
    pending={i for i in fallback if i in active and 0<=i<len(rows) and tr[i] and
             not isinstance(tr[i],row_delivery.Pending) and tr[i]!=rows[i][1] and re.search('[가-힣]',tr[i])}
    if not pending:return image
    guard=[tuple(map(int,q)) for j,(q,s,lang) in enumerate(rows) if j not in pending]
    slots=[]
    for i in sorted(pending):
        x,y,r,b=q=tuple(map(int,rows[i][0]))
        if not 0<=x<r<=pic.width or not 0<=y<b<=pic.height:continue
        tile=pic.crop(q)
        tile.thumbnail((950,950))
        ink,_=sample(tile)
        z=ts.local_region(i,q,rows[i][1],tr[i],'')
        z.update(ink=ink,role='caption',vertical=b-y>2*(r-x),bold=True)
        if min(b-y,r-x)>45:z['role']='title'
        try:
            slot=ts.reserve(q,slots,guard,pic.size)
        except ValueError:continue
        slots.append([slot,i,z])
    for box,i,z in slots:
        x,y,r,b=box
        if min(r-x,b-y)<3 or (r-x)*(b-y)>2200000:continue
        tile=image.crop(box)
        try:
            ink,contrast=sample(pic.crop(box))
            # When the slot shifted, take the contrast from the destination.
            gray=np.asarray(tile.convert('L'))
            fg=ts.color(ink)
            delta=abs(gray.astype(float)-np.mean(fg))
            outline='#101010' if sum(fg)>384 else '#FFFFFF'
            if np.median(delta)<70 or not ts.overlap(box,z['box']):
                ink='#FFFFFF' if np.median(gray)<126 else '#181818'
                outline='#101010' if ink=='#FFFFFF' else '#FFFFFF'
            z.update(ink=ink,outline=outline if (np.mean(delta<64)>.20 or gray.std()>44) else '')
            clean=tile.copy()
            if ts.overlap(box,z['box']) and not any(ts.overlap(box,other) for other in guard):
                # Restrict erasure to confirmed thin strokes. Do not flatten
                # detailed drawings or add a solid plate under uncertain text.
                mask=(contrast>35).astype('uint8')
                if min(tile.size)<=46 and .018<mask.mean()<.43:
                    mask=cv.dilate(mask,np.ones((3,3),np.uint8))
                    if mask.mean()<.76:
                        clean=Image.fromarray(cv.inpaint(np.asarray(tile),mask,2,cv.INPAINT_NS))
            layer=ts.fit_layer(z,r-x,b-y)
            if layer.width>r-x or layer.height>b-y or layer.getbbox() is None:continue
            ts.paste_letters(clean,z,layer)
            image.paste(clean,box)
            fallback.remove(i)
            import coverage_log
            coverage_log.event('placement_retry_review',index=i,box=box,initial=z['box'])
        except (OSError,cv.error,ValueError):continue
    return image
