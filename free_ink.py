"""Protect panel rules and artwork crossing the boundary of unboxed text."""
import cv2 as cv
import numpy as np
from PIL import Image
import re

def floating(pic,regions,protect,claimed):
    import api_typeset as ts
    for i,a in enumerate(regions):
        if i in claimed or not a.get('auto_margin') or ts.preserve(a) or a['outline']:continue
        if a.get('role') not in ('effect','dialogue','caption'):continue
        if max(ts.color(a['ink']) or (255,))>84 or not re.search('[가-힣]',a['ko']):continue
        x,y,r,b=q=a['box'];w,h=r-x,b-y
        if not (0<=x<r<=pic.width and 0<=y<b<=pic.height and 16<=w<=180 and 1.36*w<h<=6*w and h<=450):continue
        if a['role']!='effect' and (abs(a['angle'])>6 or w>86 or len(a['ko'])>32):continue
        others=list(protect)+[z['box'] for j,z in enumerate(regions) if i!=j]
        if any(ts.overlap(z,q) for z in others):continue
        pad=max(5,min(22,round(w*.21)))
        rect=l,t,u,v=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
        orig=np.asarray(pic.crop(rect))
        gray=cv.cvtColor(orig,cv.COLOR_RGB2GRAY)
        sl=np.s_[y-t:b-t,x-l:r-l]
        paper=np.percentile(orig[sl].reshape(-1,3),67,axis=0)
        if paper.min()<86 or paper.max()<182 or np.ptp(paper)<21:continue
        sim=np.max(abs(orig-paper),axis=2)
        if (sim[sl]<36).mean()<(.42 if a['role']=='effect' else .57):continue
        black=np.uint8(gray<106)
        # A rule can be connected to the very first handwritten character.
        rules=np.uint8((black.mean(1)[:,None]>.77)|(black.mean(0)[None,:]>.77))
        for line in (black,black[:,::-1]):
            run=np.cumprod(line,axis=1).sum(1)
            for j in np.flatnonzero(run>.49*w):
                if line is black:rules[j,:run[j]]=1
                else:rules[j,-int(run[j]):]=1
        black[rules>0]=0
        if not .046<black[sl].mean()<.4:continue
        n,ids,stats,_=cv.connectedComponentsWithStats(black)
        hits=np.bincount(ids[sl].ravel(),minlength=n)
        owners=(hits>=.72*stats[:,4])&(hits>=2)
        # A component still leaving the padded crop is not fully owned
        # by this reading, even if its interior is attached to a letter.
        owners[np.unique(np.r_[ids[:,0],ids[:,-1],ids[0],ids[-1]])]=False
        owners[0]=False
        ink=np.uint8(owners[ids])
        if ink[sl].sum()<.63*black[sl].sum():continue
        protect_line=(black>ink)|(rules>0)
        for j,k,s,d in others:
            if j<u and k<v and s>l and d>t:
                protect_line[max(0,k-t):d-t,max(0,j-l):s-l]=True
        margin=max(1,min(5,round(w*.048)))
        mask=cv.dilate(ink,np.ones((2*margin+1,)*2,np.uint8))
        mask[protect_line]=0
        if mask[sl].mean()>.73:continue
        # Interpolate where gradients matter. For textured paper, copy grain
        # from a nearby clean column on the same scan line, behind the strokes.
        clean=cv.inpaint(orig,mask,3,cv.INPAINT_NS)
        if a['role']=='effect' and w>=36:
            dx=max(3,w//3)
            free=cv.dilate(np.uint8((mask>0)|protect_line),np.ones((3,3),np.uint8))==0
            todo=mask>0
            for shift in (dx,-dx,dx*2,-dx*2):
                donor=np.roll(orig,shift,axis=1)
                valid=todo&np.roll(free,shift,axis=1)
                if shift>0:valid[:,:shift]=False
                else:valid[:,shift:]=False
                valid&=np.max(abs(donor.astype('int16')-clean),2)<59
                clean[valid]=donor[valid]
                todo[valid]=False
        # Sample each scanline separately. A coloured background may
        # change abruptly within a glyph (a floor or a panel border).
        for row in np.flatnonzero(mask.any(axis=1)):
            safe=(mask[row]==0)&(gray[row]>125)&~protect_line[row]
            if safe.sum()<4:continue
            samples=orig[row,safe]
            tone=np.median(samples,axis=0)
            if (np.max(abs(samples-tone),axis=1)<18).mean()>.69:
                clean[row,mask[row]>0]=np.uint8(tone)
            elif (sim[sl]<26).mean()>.55 and (sim[row,safe]<26).sum()>4:
                clean[row,mask[row]>0]=np.uint8(np.median(orig[row,safe&(sim[row]<26)],0))
        style=dict(a,align='center',vertical=True)
        # Measure a clear rectangle between protected contours before
        # drawing. Preserve both sides of a two-column handwritten aside.
        left,top,right,bottom=0,0,w,h
        avoid=cv.dilate(np.uint8(protect_line),np.ones((3,3),np.uint8))[sl]
        for k in range(h//5):
            if avoid[top].mean()<.66:break
            top+=1
        for k in range(h//5):
            if avoid[bottom-1].mean()<.66:break
            bottom-=1
        for k in range(w//2):
            if avoid[top:bottom,left].sum()<=1:break
            left+=1
        for k in range(w//3):
            if avoid[top:bottom,right-1].sum()<=1:break
            right-=1
        for k in range(h//4):
            if avoid[top,left:right].sum()<=1:break
            top+=1
        for k in range(h//4):
            if avoid[bottom-1,left:right].sum()<=1:break
            bottom-=1
        if right-left<.34*w or bottom-top<.66*h:continue
        if a['role']=='dialogue' and len(a['ko'])>4 and right-left>.47*(bottom-top):
            style.update(vertical=False,align='center',paper=True,single_line=False)
            if ' ' not in a['ko'] and len(a['ko'])<=7:style['vertical']=True
        if a['role']=='caption' and 2<=len(a['ko'].splitlines())<=4:
            style.update(vertical=False,align='left',paper=True)
            right=max(left+10,right-max(2,w//10))
        if a['role']=='effect' and h>1.45*w and len(a['ko'])<=3 and abs(a['angle'])>=10:
            style.update(angle=round(a['angle']*.6))
        target=x+left,y+top,x+right,y+bottom
        try:layer=ts.fit_layer(style,right-left,bottom-top)
        except (ValueError,OSError,cv.error):continue
        if layer.height<7 or layer.width<7:continue
        dx=left+(right-left-layer.width)//2
        dy=top+(bottom-top-layer.height)//2
        if np.any((np.asarray(layer.getchannel('A'))>40)&(avoid[dy:dy+layer.height,dx:dx+layer.width]>0)):continue
        yield i,rect,Image.fromarray(clean),Image.fromarray(mask*255),target,style
def bottom_art(pic,rect,a):
    """Keep large closed line art crossing the bottom of a handwritten paragraph."""
    x,y,r,b=rect
    h,w=b-y,r-x
    lines=a.get('source','').count('\n')+1
    if (lines<3 or w<1.6*h or min(w,h)<72 or h*w>900000 or a.get('vertical')
            or abs(a.get('angle',0))>7 or a.get('role') not in ('text','caption')):return
    pitch=h/lines
    if pic.height-b<.52*pitch:return
    field=np.asarray(pic.crop((x,y,r,min(pic.height,b+round(2*pitch)))))
    if (field[:h].min(2)>201).mean()<.59:return
    _,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(field.max(2)<145))
    l,t,d,f,count=stats.T
    ok=((t>.60*h)&(t<h-.33*pitch)&(t+f>=h+.5*pitch)&(f>1.6*pitch)&
        (d>1.15*pitch)&(d<.34*w)&(l>0)&(l+d<w)&(count>.10*d*f))
    ok[0]=False
    if not ok.any():return
    ink=np.uint8(ok[ids])*255
    contours,_=cv.findContours(ink,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    if not any(cv.contourArea(c)>pitch*pitch for c in contours):return
    cv.drawContours(ink,contours,-1,255,-1)
    mask=cv.dilate(ink,np.ones((5,5),np.uint8))[:h]
    # A letter connected to the drawing still belongs to the line if it
    # shares the baseline of several glyphs on either side.
    for i in np.flatnonzero(ok):
        nearby=((abs(t-t[i])<.35*pitch)&(abs(l-l[i])<4*pitch)&
                (f>.33*pitch)&(f<1.1*pitch)&(d<1.25*pitch)&~ok)
        if nearby.sum()<3:continue
        ends=t[nearby]+f[nearby]
        stop=int(np.median(ends))
        if stop>=h-.12*pitch or np.std(ends)>.22*pitch:continue
        start=max(0,l[i]-2)
        span=mask[:stop+2,start:l[i]+d[i]+2]
        if np.count_nonzero(span)<pitch*pitch*.68:span[:]=0
    if not mask.any():return
    return Image.fromarray(mask),(x,y,r,y+int(np.nonzero(mask)[0].min())-2)
