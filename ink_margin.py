"""Find clipped stroke tips without removing a neighbouring line."""
import cv2 as cv
import numpy as np
from print_accents import expand

def extend(src,rect,stencil,owners,fill):
    x,y,r,b=rect
    h,w=b-y,r-x
    dx,dy=max(3,round(.29*h)),max(3,round(.29*h))
    l,t=max(0,x-dx),max(0,y-dy)
    z,d=min(src.shape[1],r+dx),min(src.shape[0],b+dy)
    tile=src[t:d,l:z].astype('float32')
    core=np.zeros(tile.shape[:2],'uint8')
    core[y-t:b-t,x-l:r-l]=stencil
    seed=core.copy()
    allow=False
    if isinstance(fill,str):
        # Peak text luminance on coloured paper, not highlights in adjacent art.
        near=tile.min(2)>147
    elif np.min(fill)>209:
        orig=tile[core!=0]
        fg=orig[orig.min(1)<140]
        if not fg.size:return (l,t,z,d),core
        ink=np.median(fg,axis=0)
        if ink.max()<80:
            near=tile.max(2)<163
            allow=True
        else:near=np.max(abs(tile-ink),2)<83
    else:
        if np.max(fill)<45:
            # The mask already contains the full width of the bright glyphs.
            # A second grow over pale adjacent artwork destroys the keyline.
            return (l,t,z,d),core
        near=(tile.max(2)>160)&((tile.min(2)>140)|(np.ptp(tile,axis=2)>100))
    if not near.any():return (l,t,z,d),core
    n,ids,stats,_=cv.connectedComponentsWithStats(near.astype('uint8'))
    counts=np.bincount(ids[seed!=0],minlength=n)
    kept=(counts>0)&(counts>np.where(np.maximum(stats[:,2],stats[:,3])<.38*h,.045,.23)*stats[:,4])
    kept[0]=False
    for j,(a,b0,ww,hh,area) in enumerate(stats):
        if allow and j and not kept[j] and max(ww,hh)<.43*h and area>=2:
            # Isolated dots can sit beyond the cut above/after the last letter.
            gap=max(x-l-a-ww,a-r+l,y-t-b0-hh,b0-b+t)
            if gap<=.14*h and x-l-.20*h<a<r-l+.20*h and y-t-.25*h<b0<b-t+.14*h:
                kept[j]=True
        if j and not kept[j] and max(ww,hh)<.43*h and (a+ww<=x-l+1 or a>=r-l-1):
            if x-l-.16*h<a<r-l+.17*h and y-t+.28*h<b0 and b0+hh<b-t+.16*h and area>=2:
                kept[j]=True
    grown=expand(kept[ids],1)
    free=owners[t:d,l:z]==0
    core[(grown!=0)&free]=1
    if allow:
        for owner in np.unique(owners[t:d,l:z][grown!=0]):
            if owner<=0:continue
            other=owners[t:d,l:z]==owner
            # A neighbouring process-colour headline cannot own black glyph
            # ends. Keep dark illustrations and black neighbours protected.
            sy,sx=np.where(other)
            if not len(sy):continue
            u,v=l+int(sx.mean()),t+int(sy.mean())
            around=src[max(v-h,0):v+h,max(u-h,0):u+h]
            colors=around[owners[max(v-h,0):v+h,max(u-h,0):u+h]==owner]
            if (len(colors)>24 and (np.ptp(colors,axis=1)>95).mean()>.055
                and (colors.min(1)>210).mean()>.40 and (colors.max(1)<80).mean()<.12):
                core[(grown!=0)&other]=2
    return (l,t,z,d),core

def apply(src,base,solid,owners,idx,rect,stencil,fill):
    (l,t,z,d),m=extend(src,rect,stencil,owners,fill)
    ids=owners[t:d,l:z]
    used=(m>0)&((ids==idx)|(ids==0)|(m==2))
    if isinstance(fill,str):
        sub=src[t:d,l:z]
        dark=fill=='dark'
        if dark:
            # Fill from dark stroke outlines. Inpainting over adjacent bright
            # pixels in nine-point type leaves pale fragments between letters.
            used|=(expand((sub.min(2)>97)&(m>0),1)>0)&(ids==idx)
        # Ignore any unmasked neighboring highlights in the interpolation.
        fill=cv.inpaint(sub,used.astype('uint8'),3,cv.INPAINT_NS)[used]
        if dark:fill=np.minimum(fill,62)
    elif np.min(fill)>209:
        sub=src[t:d,l:z]
        # Replace only samples with the paper estimate from their own
        # neighbourhood. An exact white fill leaves hard-edged ghost shapes.
        paper=(sub.min(2)>205)&~used
        width=max(5,round(min(m.shape)*.28))|1
        weight=cv.boxFilter(paper.astype('float32'),-1,(width,width))
        smooth=cv.boxFilter(sub.astype('float32')*paper[:,:,None],-1,(width,width))
        bg=(smooth+.06*fill)/(weight[:,:,None]+.06)
        fill=bg[used].round().clip(0,255)
    base[t:d,l:z][used]=fill
    solid[t:d,l:z][used]=1
