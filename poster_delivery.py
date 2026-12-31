"""Last in-image placement for detected Japanese print on crowded ads."""
import re
import cv2 as cv
import numpy as np
import legibility,quality,text_regions as tx

def retry(src,canvas,rows,translations,unplaced,scale,family,skip):
    H,W=src.shape[:2]
    if not any(l=='일본어' and re.search(r'話|発売|無料|増量|增量|記念|開催|配信|フェア|キャンペーン|[0-9]時|[0-9]月|コミック|先行|完結|限定|新刊|作品',s) for _,s,l in rows):return
    for i,((q,s,l),value) in enumerate(zip(rows,translations)):
        if (i in skip or l!='일본어' or not value or value==s or not re.search('[가-힣]',value)
                or quality.has_latin(s) or len(re.findall('[ぁ-ヺ一-鿿]',s))<2
                or any(getattr(q,tag,False) for tag in ('effect','caption','panel','local_ink'))):continue
        x,y,r,b=q
        w,h=r-x,b-y
        if min(w,h)<12 or max(w,h)<48 or w*h>.155*W*H or max(w,h)<min(w,h)*1.3:continue
        needs=i in unplaced
        if not needs:
            raw=src[y:b,x:r]
            draw=canvas.crop(tuple(j*scale for j in q)).resize((w,h))
            keep,new,change,density=legibility.residual(raw,np.asarray(draw))
            if not (.028<=density<=.42 and keep>.55 and change<.34 and new<.53):continue
        rect=tuple(q)
        for j,(p,other,_) in enumerate(rows):
            if j==i or not tx.covered(rect,p):continue
            if not translations[j] or quality.has_latin(other):
                rect=None
                break
            # Preserve separate titles and smaller units within the same line.
            rect=legibility.split_edges(rect,p)
            if not rect:break
        if not rect or tx.area(rect)<w*h*.65:continue
        a,c,e,f=rect
        if min(e-a,f-c)<11 or max(e-a,f-c)<len(value.replace(' ',''))*5:continue
        data=src[c:f,a:e]
        density=(cv.Canny(cv.cvtColor(data,cv.COLOR_RGB2GRAY),50,130)>0).mean()
        if not .024<density<.46:continue
        tile=legibility.patch(data,' '.join(value.split()),family,scale,False,f-c>e-a)
        if tile is not None:
            canvas.paste(tile,(a*scale,c*scale))
            if needs:unplaced.remove(i)
