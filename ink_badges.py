"""Preserve inset circular letters and curved keys in display typography."""
import cv2 as cv
import numpy as np
from PIL import Image
from print_accents import expand,nearby
from print_geometry import place,bands
from ink_transfer import rim

def medallion(src,box,text,family,draw):
    x,y,r,b=box
    h,w=b-y,r-x
    chars=''.join(text.split())
    if h<58 or not 2.1*h<w<6*h or not 3<=len(chars)<=14:return
    margin=min(y,round(.093*h))
    z=min(src.shape[1],r+round(.32*h))
    y-=margin
    h+=margin
    a=src[y:b,x:z].astype('float32')
    pigment=(np.ptp(a,2)>140)&(a.max(2)>210)
    if not .035<pigment.mean()<.38:return
    # A separate circular spot colour has a white core, a white outer
    # margin and an unrelated dominant lettering colour on the same line.
    n,ids,stats,centers=cv.connectedComponentsWithStats(pigment.astype('uint8'))
    for j,(l,t,u,v,count) in enumerate(stats):
        if not j or min(u,v)<.42*h or not .83<u/v<1.19 or t+v>=h-1 or l+u>=z-x-1:continue
        if not .36*u*v<count<.78*u*v or t+v*.5<.25*h:continue
        cx=l+u*.5
        cy=t+v*.5
        dist=np.hypot((np.arange(z-x)-cx)/u,(np.arange(h)[:,None]-cy)/v)
        circle=dist<.52
        if (a[dist<.32].min(1)>220).mean()<.16:continue
        if (a[(dist>.53)&(dist<.60)].min(1)>224).mean()<.54:continue
        color=np.median(a[ids==j],0)
        if np.std(a[ids==j],0).max()>27:continue
        strong=(np.ptp(a,2)>90)&(a.max(2)>226)&~circle
        if strong.mean()<.045:continue
        ink=np.median(a[strong],0)
        if np.linalg.norm(color-ink)<112:continue
        ink_mask=nearby(a,ink,42)&~circle
        # Padding can include a distinct hue from the line above.
        ink_mask[:margin]&=nearby(a[:margin],ink,29)
        if ink_mask.mean()<.054:continue
        # Map the enclosed letter by relative advance. Use real edges for
        # the text on either side and paint the badge over its own centre.
        index=round(cx/w*len(chars)-.5)
        index=min(len(chars)-1,max(0,index))
        if cx>.81*w:index=len(chars)-1
        layer=Image.new('RGBA',(z-x,h))
        letter=draw(chars[index],(round(.68*u),round(.72*v)),[255]*3,color,None,family or 'Jua',False,weight=820,axis=False,fit=True,outline=False)
        if not letter:return
        place(layer,letter,(l,t,l+u,t+v))
        restore=expand(ink_mask,round(.114*h))
        restore[dist<.61]=0
        # Estimate the surrounding pastel paper from both margins rather
        # than diffusing a neighbouring badge into the vacant strokes.
        sample=(np.ptp(a,2)>32)&(np.ptp(a,2)<91)&(a.max(2)>227)&(a.min(2)>161)
        paper=a[sample]
        if len(paper)<.09*h*w:return
        ground=np.median(paper,0)
        if np.std(paper,axis=0).max()>19:return
        restore[nearby(a,color,51)]=0
        # An illustration or second badge may intrude into the crop.
        other=(np.ptp(a,2)>110)&~nearby(a,ink,55)&~nearby(a,color,55)
        restore[expand(other,1)>0]=0
        for start,end,word in [(0,l,chars[:index]),(l+u,w,chars[index+1:])]:
            if not word:continue
            ys,xs=np.where(ink_mask[:,start:end])
            if len(ys)<.022*h*(end-start):return
            # Fit along the underlying tilt. Preserve variable sizes.
            edges=np.linspace(start+xs.min(),start+xs.max()+1,len(word)+1).round().astype(int)
            for ch,m,k in zip(word,edges,edges[1:]):
                yy=np.where(ink_mask[:,m:k])[0]
                if len(yy)<.018*h*(k-m):return
                low,high=np.percentile(yy,[2,98]).round().astype(int)
                if high-low<.28*h:return
                run=draw(ch,(k-m,high-low),ink,[255]*3,None,family or 'Jua',False,weight=840,axis=False,fit=True,outline=False)
                if not run:return
                sub=Image.new('RGBA',layer.size)
                place(sub,run,(m,low,k,high))
                layer.alpha_composite(rim(sub,round(.053*h),[255]*3))
        # Reuse the actual disk and its contour. Only replace the interior.
        center=(dist<.465)
        plate=np.zeros((h,z-x,4),'uint8')
        plate[center,:3]=color
        plate[center,3]=255
        # Feather a narrow margin of the fill where the underlying paper
        # has a gradual change in tone. Keep the counter and its rim crisp.
        ramp=np.array([np.median(row[valid],axis=0) if valid.sum()>12 else ground
                       for row,valid in zip(a,sample)])
        ramp=cv.GaussianBlur(ramp[:,None,:],(1,19),4)
        wash=np.broadcast_to(ramp,a.shape)
        plate[restore>0,:3]=wash[restore>0]
        plate[restore>0,3]=255
        # A second coloured disk may straddle the boundary of a neighbouring
        # line. Never extend the surrounding wash into it.
        plate[(dist>.64)&nearby(a,color,75)]=0
        fixed=Image.fromarray(plate)
        fixed.alpha_composite(layer)
        return (x,y,z,b),restore,fixed

def curved(tile,text,family,draw):
    h,w=tile.shape[:2]
    if h<82 or not 2.3*h<w<6*h:return
    segments=bands(tile)
    if not segments or len(segments)!=2:return
    a=tile.astype('float32')
    vivid=np.minimum(*[np.max(abs(a-c),axis=2) for _,c in segments])<53
    outline=(a.max(2)<135)&(expand(vivid,round(.063*h))>0)
    if outline.mean()<.028 or not .18<vivid.mean()<.55:return
    if (a.min(2)>214).mean()<.21:return
    dark=np.median(a[outline],0)
    chars=''.join(text.split())
    if not 3<=len(chars)<=10:return
    # Exclude small spots and illustration regions at the outer edge.
    n,ids,stats,_=cv.connectedComponentsWithStats(vivid.astype('uint8'))
    valid=(stats[:,4]>.0025*w*h)&(stats[:,3]<.92*h)
    valid[0]=False
    vivid=valid[ids]
    if not vivid.any():return
    outline&=expand(vivid,round(.045*h))>0
    vivid[:,round(.98*w):]=False
    yy,xx=np.where(vivid)
    if np.ptp(xx)<.81*w:return
    track=np.polyfit(xx/w,yy/h,2)
    edges=np.linspace(xx.min(),xx.max()+1,len(chars)+1).round().astype(int)
    layer=Image.new('RGBA',(w,h))
    for ch,l,r in zip(chars,edges,edges[1:]):
        ys=np.where(vivid[:,l:r])[0]
        if len(ys)<.08*h*(r-l):return
        t,b=np.percentile(ys,[3,97]).round().astype(int)
        height=min(round(.66*h),b-t)
        t=max(round(.15*h),min(round(.28*h),(b+t-height)//2))
        b=t+height
        mid=(l+r)/2/w
        color=segments[int(mid>segments[1][0])][1]
        run=draw(ch,(round(.91*(r-l)),b-t),color,dark,None,family or 'Jua',False,weight=900,axis=False,outline=False,fit=True)
        if not run:return
        angle=np.degrees(np.arctan(np.polyval(np.polyder(track),mid)*h/w))
        place(layer,run.rotate(-angle,Image.Resampling.BICUBIC,expand=True),(l,t,r,b))
    layer=rim(layer,round(.009*h),[255]*3)
    layer=rim(layer,round(.016*h),dark)
    mask=expand(vivid|outline,round(.045*h))
    mask[:round(.085*h)]=0
    mask[round(.95*h):]=0
    # Do not include the ribbon above or artwork below the title.
    for u in range(0,w,max(5,h//5)):
        patch=vivid[:,u:u+h//5]
        ys=np.where(patch)[0]
        if not len(ys):continue
        mask[:max(0,int(np.min(ys)) - round(.064*h)),u:u+h//5]=0
        mask[int(np.max(ys))+round(.064*h):,u:u+h//5]=0
    return mask,rim(layer,round(.039*h),[255]*3),None
