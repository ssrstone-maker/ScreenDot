"""Refine edge ownership before the Korean lettering pass."""
import cv2 as cv
import numpy as np
from PIL import Image
from stroke_ownership import near, window, stencil, dilate


def reflected_sector(src,dist,u,v,radius,gap,blocked,out):
    """Match a surviving radial ornament against the opposite side of a disc."""
    # Estimate the reflection axis from preserved detail on BOTH sides
    # of the missing strip. Never reflect lettering from the central field.
    radial=(dist>radius*.615)&(dist<radius*.903)
    valid=radial&~gap&~blocked&(src.min(2)<185)&(np.ptp(src,axis=2)>60)
    context=dilate(gap,max(3,round(radius*.09)))&valid
    yy,xx=np.nonzero(context)
    if len(xx)<.45*radius:return
    dx,dy=xx-u,yy-v
    hue=src[:,:,0]-src[:,:,2]
    best=None
    axis=np.arctan2(dy.mean(),dx.mean())
    for phi in np.linspace(2*axis-.55,2*axis+.55,127):
        # reflect around the diameter orthogonal to the missing sector
        cs,sn=np.cos(phi),np.sin(phi)
        i=np.rint(u-cs*dx-sn*dy).astype(int)
        j=np.rint(v-sn*dx+cs*dy).astype(int)
        score=(np.minimum(1,hue[j,i]/100)*valid[j,i]).mean()
        if best is None or score>best[0]:best=score,cs,sn
    if best[0]<.53:return
    _,cs,sn=best
    repair=gap&(dist>.64*radius)&(dist<radius*.962)
    if best[0]>.80:
        # Include the narrow seam of a matched ornament to avoid joining
        # two halves of a motif across a high-contrast stroke.
        repair|=dilate(gap,round(.055*radius))&(dist>.657*radius)&(dist<.875*radius)&~blocked
    j,i=np.nonzero(repair)
    dx,dy=i-u,j-v
    sx=np.float32(u-cs*dx-sn*dy).reshape(-1,1)
    sy=np.float32(v-sn*dx+cs*dy).reshape(-1,1)
    if len(i)>30000 or len(i)<3:return
    donor=cv.remap(np.uint8(src),sx,sy,cv.INTER_LINEAR)[:,0].astype(float)
    background=np.percentile(donor,86,axis=0)
    detail=np.clip(background-donor,0,255)
    if (detail.max(1)>120).mean()>.35:return
    if (background<175).any():return
    # Transfer the measured pattern relative to the local colour, so that
    # a shadow on the donor side is not printed on the illuminated side.
    neutral=dilate(gap,round(.09*radius))&~gap&radial&~blocked
    neutral&=(src.min(2)>180)&(np.ptp(src,axis=2)>30)
    if neutral.sum()>24:
        base=np.median(src[neutral],axis=0)
        out[j,i]=np.uint8(np.clip(base-.58*detail,0,255))
    else:out[j,i]=np.uint8(np.clip(out[j,i]-.64*detail,0,255))
    return best[0]


def open_ring(pic,page,a,blocked):
    """Bridge a small missing sector only when a measured, circular rim intersects type."""
    if not (a.get('role')=='text' and (a.get('outline') or '').upper()=='#FFFFFF'
            and a.get('surface')=='plain' and a.get('angle')):return
    x,y,r,b=a['box']
    h=b-y
    if not 24<h<=300 or r-x<2*h:return
    q=window(pic,a['box'],round(2.25*h))
    src=np.asarray(pic.crop(q),dtype='int16')
    out=np.array(page.crop(q))
    coloured=(np.ptp(src,axis=2)>55)&(src.min(2)<160)
    cleared=stencil(q,[a['box']])&(src.max(2)<90)&(out.min(2)>228)
    if cleared.sum()<32:return
    contours=cv.findContours(np.uint8(coloured),cv.RETR_LIST,cv.CHAIN_APPROX_NONE)[0]
    for c in sorted(contours,key=len,reverse=True)[:12]:
        if len(c)<2*h:continue
        hull=cv.convexHull(c)
        if len(hull)<25:continue
        (u,v),(w,d),_=cv.fitEllipse(hull)
        if not (.66*h<w<2.8*h and abs(w-d)<.025*w):continue
        radius=(w+d)/4
        if min(u,v,out.shape[1]-u,out.shape[0]-v)<radius+1:continue
        yy,xx=np.ogrid[:out.shape[0],:out.shape[1]]
        dist=np.hypot(xx-u,yy-v)
        if not (cleared&(abs(dist-radius)<.07*radius)).any():continue
        # Require two-sided support and an unbroken majority of the arc.
        theta=np.linspace(-np.pi,np.pi,720,endpoint=False)
        rs=np.arange(round(.64*radius),round(radius)+2)
        sx=np.rint(u+np.cos(theta)[:,None]*rs).astype(int).clip(0,out.shape[1]-1)
        sy=np.rint(v+np.sin(theta)[:,None]*rs).astype(int).clip(0,out.shape[0]-1)
        arc=coloured[sy,sx][:,-max(4,round(radius*.055)):].any(1)
        if not .77<arc.mean()<.99:continue
        blank=(out.min(2)>226)&(np.ptp(out,axis=2)<22)
        extent=dilate(cleared,max(3,round(.17*radius)))
        fixed=stencil(q,blocked)
        blank|=dilate(blank,2)&(out.min(2)>209)&(np.ptp(out,axis=2)<40)
        missing=(dist<=radius+1)&(dist>.64*radius)&blank&extent&~fixed
        j,i=np.nonzero(missing)
        if not len(j):continue
        angles=np.rint((np.arctan2(j-v,i-u)+np.pi)*360/np.pi).astype(int)%720
        # Interpolate from comparable adjacent radial strips on either side.
        strips=src[sy,sx]
        start=int(np.angle(np.exp(1j*angles*np.pi/360).mean())*360/np.pi)
        offsets=(np.arange(720)-start+360)%720-180
        adjacent=arc&(abs(offsets)>45)&(abs(offsets)<90)
        if adjacent.sum()<35:continue
        profile=np.median(strips[adjacent],axis=0)
        if profile[:,0].mean()>242 and profile[:,2].mean()>230:continue
        # Match the nearer shoulder's paper tone, not the average of
        # a highlighted and shaded sector.
        tint=np.percentile(strips[adjacent],74,axis=0)
        profile[:-max(5,round(.07*radius))]=tint[:-max(5,round(.07*radius))]
        rr=dist[j,i]-rs[0]
        out[j,i]=np.column_stack([np.interp(rr,np.arange(len(rs)),ch) for ch in profile.T])
        # Include the antialiased outer edge of the interrupted contour.
        halo=dilate(missing,2)&extent&~fixed&(dist<=radius+1)&(dist>.88*radius)
        rr=dist[halo]-rs[0]
        out[halo]=np.column_stack([np.interp(rr,np.arange(len(rs)),ch) for ch in profile.T])
        reflected_sector(src,dist,u,v,radius,missing,fixed,out)
        page.paste(Image.fromarray(out),q)
        a['arc_pixels']=len(j)
        return


def keyline(pic,page,a,blocked):
    """Even out a saturated extruded outline, retaining the actual outer contour."""
    from api_typeset import color
    edge=color(a.get('outline') or '')
    x,y,r,b=a['box']
    h=b-y
    if not (edge and np.ptp(edge)>72 and a.get('role')=='title'
            and a.get('surface')=='art' and (a.get('fx') or {}).get('curve')
            and 16<=h<=120 and 5*h<r-x<=2000):return
    q=window(pic,a['box'],max(4,h//4))
    raw=np.asarray(pic.crop(q),dtype='int16')
    out=np.array(page.crop(q))
    base=near(raw,edge,34)
    bound=stencil(q,[a['box']])
    active=near(out.astype('int16'),edge,38)&bound
    if active.sum()<.70*bound.sum() or base.sum()<.14*bound.sum():return
    tone=np.median(raw[base&bound],axis=0) if (base&bound).any() else None
    if tone is None:return
    # A small closing joins notches smaller than the source outline.
    k=max(2,min(9,round(h*.14)))
    hull=cv.morphologyEx(np.uint8(active),cv.MORPH_CLOSE,
                         cv.getStructuringElement(cv.MORPH_ELLIPSE,(k*2+1,k*2+1)))>0
    hull=cv.morphologyEx(np.uint8(hull),cv.MORPH_OPEN,
                         cv.getStructuringElement(cv.MORPH_ELLIPSE,(k*2+1,k*2+1)))>0
    work=hull&bound&~stencil(q,blocked)
    work&=active|((out.min(2)>118)&(np.ptp(out,axis=2)<120))
    shade=cv.GaussianBlur(out,(0,0),max(1.,k*.45))
    flat=work&near(shade.astype('int16'),tone,22)
    out[work]=tone
    out[flat]=.82*tone+.18*shade[flat]
    # Rejoin isolated pinholes and round ragged notches in the outline.
    mask=cv.morphologyEx(np.uint8(active),cv.MORPH_CLOSE,np.ones((3,2*k+1),np.uint8))
    alpha=cv.GaussianBlur(np.float32(mask),(0,0),1.1)
    fill=(alpha>.25)&~stencil(q,blocked)&bound
    fill&=(out.min(2)>115)&(np.ptp(out,axis=2)<122)
    mix=np.clip((alpha[fill,None]-.25)*2,0,1)
    out[fill]=np.uint8(tone*mix+out[fill]*(1-mix))
    page.paste(Image.fromarray(out),q)


def fibre(pic,page,rows,protected):
    """Copy nearby paper grain into changed stroke pixels on a painted sheet."""
    pens=[a for a in rows if a.get('_pen') and a.get('angle') and a.get('surface')=='art']
    if len(pens)<4 or pic.width*pic.height>2400000 or min(pic.size)<64:return
    q=(0,0,*pic.size)
    src=np.asarray(pic,dtype='int16')
    dst=np.array(page)
    gray=cv.cvtColor(dst,cv.COLOR_RGB2GRAY)
    original=cv.cvtColor(np.uint8(src),cv.COLOR_RGB2GRAY)
    delta=np.abs(src-dst).max(2)
    scope=stencil(q,[a['box'] for a in rows if a.get('auto_margin') and
                     (a.get('_pen') or a.get('role')=='logo')])
    scope&=~stencil(q,protected+[a['box'] for a in rows if not a.get('auto_margin')])
    known=(np.ptp(src,axis=2)<58)&(original>104)&(original<215)&(delta<6)
    safe=cv.erode(np.uint8(known),np.ones((5,5),np.uint8))>0
    changed=scope&(delta>8)&(gray>108)&(gray<211)&(np.ptp(dst,axis=2)<53)
    if safe.mean()<.06 or changed.sum()<120:return
    # Preserve paper samples even when they fall inside a dilated mask.
    close=cv.morphologyEx(original,cv.MORPH_CLOSE,np.ones((9,9),np.uint8))
    grain=original.astype('float32')-cv.GaussianBlur(original.astype('float32'),(0,0),2.4)
    tint=src-dst
    keep=changed&(close-original<9)&(original>110)&(original<208)&(np.ptp(tint,axis=2)<9)&(delta<16)
    dst[keep]=src[keep]
    changed&=~keep
    # Search by colour and displacement. Copy only the high frequencies.
    best=np.full(gray.shape,1000.,np.float32)
    high=np.zeros_like(best)
    for dy,dx in ((0,9),(0,-9),(9,0),(-9,0),(16,12),(-16,-12),(0,25),(0,-25),(25,0),(-25,0)):
        a,b=slice(max(0,dy),min(pic.height,pic.height+dy)),slice(max(0,dx),min(pic.width,pic.width+dx))
        c,d=slice(max(0,-dy),min(pic.height,pic.height-dy)),slice(max(0,-dx),min(pic.width,pic.width-dx))
        diff=np.abs(src[c,d]-dst[a,b]).max(2)+.23*(abs(dx)+abs(dy))
        pick=safe[c,d]&changed[a,b]&(diff<best[a,b])
        best[a,b][pick]=diff[pick]
        high[a,b][pick]=grain[c,d][pick]
    dst[changed]=np.uint8(np.clip(dst[changed]+high[changed,None].clip(-12,12)*.82,0,255))
    page.paste(Image.fromarray(dst))

def radial_gap(vertices, start,end,h):
    # Two alternating radii describe a burst. Require agreement in
    # pitch, radius and phase on both sides of the missing contour.
    p=vertices.astype(float)
    d=np.linalg.norm(p-np.roll(p,1,axis=0),axis=1)
    mask=(d>h*.165)&(d<h*.26)
    runs=[]
    for i in np.where(mask&~np.roll(mask,1))[0]:
        j=i
        while j<i+len(p) and mask[j%len(p)]:j+=1
        if j-i>=4:
            run=p[np.arange(i-1,j)%len(p)]
            if run[0,1]>run[-1,1]:run=run[::-1]
            runs.append(run)
    if len(runs)>12:return
    for left in runs:
        if abs(left[-1,1]-start)>.22*h:continue
        for right in runs:
            if abs(right[0,1]-end)>.23*h:continue
            for shift in (0,1):
                pts=np.vstack([left,right])
                parity=np.r_[np.arange(len(left))%2,(np.arange(len(right))+shift)%2]
                mat=np.column_stack((2*pts,parity,1-parity))
                cx,cy,_,_=np.linalg.lstsq(mat,(pts**2).sum(1),rcond=None)[0]
                dx,dy=pts.T-np.array([[cx],[cy]])
                r=np.hypot(dx,dy)
                phi=np.unwrap(np.arctan2(dy,dx))
                step=np.median(np.diff(phi))
                radii=np.array([r[parity==i].mean() for i in range(2)])
                if (not .015<abs(step)<.36 or np.ptp(radii)<.08*h or
                        np.abs(r-radii[parity]).max()>.015*h):continue
                gap=len(left)-1
                jumps=np.diff(phi)/step
                n=round(jumps[gap])
                if not 3<=n<=40 or abs(n-jumps[gap])>.35 or (gap+n)%2!=shift:continue
                if np.abs(np.delete(jumps,gap)-1).max()>.20:continue
                angles=np.linspace(phi[gap],phi[gap+1],n+1)
                rr=radii[(np.arange(n+1)+gap)%2]
                line=np.column_stack((cx+rr*np.cos(angles),cy+rr*np.sin(angles)))
                line[[0,-1]]=pts[[gap,gap+1]]
                return line


def burst_edge(original,tile,guard,yy,dist,edge,sign,tint,h):
    if h<82:return
    probe=np.clip(edge+sign*12,0,tile.shape[1]-1)
    swatch=np.median(original[yy,probe],axis=0)
    if np.ptp(swatch)<95 or np.abs(swatch-tint).max()<105:return
    solid=np.abs(original-swatch).max(2)<32
    contours=cv.findContours(np.uint8(solid),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:return
    outline=max(contours,key=cv.contourArea)
    vertices=cv.approxPolyDP(outline,max(1.5,h*.01),True)[:,0,:]
    line=radial_gap(vertices,yy[0],yy[-1],h)
    if line is None or np.max(abs(line[:,0]-np.median(edge)))>.36*h:return
    # Rasterise only inside the removed halo. Ignore all unrelated ink.
    outer=tile.shape[1] if sign>0 else -1
    pts=np.vstack((line,[outer,line[-1,1]],[outer,line[0,1]]))
    mask=np.zeros(tile.shape[:2],np.uint8)
    cv.fillPoly(mask,[np.int32(np.rint(pts*16))],255,lineType=cv.LINE_AA,shift=4)
    alpha=mask[yy,:,None]/255.
    patch=tile[yy]
    ok=(dist>2.5)&(dist<.46*h)&~guard[yy]
    ok&=np.abs(patch-tint).max(2)<14
    ok&=(yy[:,None]>=line[0,1])&(yy[:,None]<=line[-1,1])
    if ok.sum()<.012*h*h:return
    patch[ok]=np.rint((tint*(1-alpha)+swatch*alpha)[ok])
    tile[yy]=patch
    # Remove faint antialiased fringe of the old halo, never the black line.
    zone=np.zeros_like(mask)
    zone[yy]=np.uint8((dist>3.6)&(dist<.47*h))
    zone=cv.dilate(zone,np.ones((13,5),np.uint8))>0
    zone[yy]&=dist>3.6
    for base in (tint,swatch):
        err=np.abs(tile-base).max(2)
        surrounded=cv.boxFilter(np.float32(err<6),-1,(7,7))>.62
        tile[zone&surrounded&(err<66)&~guard]=base


def bridge_balloon(pic,page,a,blocked):
    """Estimate a convex side cut by a white text halo from two intact ends."""
    if not (a.get('role')=='dialogue' and a.get('speech') and a.get('flow')=='columns'
            and (a.get('outline') or '').upper()=='#FFFFFF' and a.get('surface')=='art'):return
    x,y,r,b=a['box']
    h,w=b-y,r-x
    if not 50<=h<=420 or not 15<=w<h*.68:return
    q=window(page,a['box'],h)
    tile=np.array(page.crop(q))
    original=np.asarray(pic.crop(q))
    x,y,r,b=x-q[0],y-q[1],r-q[0],b-q[1]
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(tile.min(2)>242))
    counts=np.bincount(ids[y:b,x:r].ravel(),minlength=n)
    if n<2 or max(counts[1:])<.45*w*h:return
    label=1+counts[1:].argmax()
    u,v,ww,hh,area=stats[label]
    if not (.7*h<ww<3*h and h<hh<4*h and area>.51*ww*hh):return
    white=ids==label
    guard=stencil(q,blocked)
    dark=tile.max(2)<95
    for sign in (1,-1):
        if sign*(x+r-2*u-ww)<.3*ww:continue
        rim=dark&dilate(white,4)
        jj,ii=np.nonzero(rim)
        valid=sign*(ii-u-ww/2)>.11*ww
        jj,ii=jj[valid],ii[valid]
        before=jj[jj<y+.27*h]
        after=jj[jj>b-.27*h]
        if len(before)<16 or len(after)<16:continue
        start,end=int(before.max()),int(after.min())
        if not (.6*h<end-start<1.25*h):continue
        length=end-start
        span=max(7,int(.06*h))
        anchors=[]
        for j,d in ((start,-1),(end,1)):
            hit=((jj-j)*d>=0)&((jj-j)*d<span)
            if hit.sum()<span*1.6:break
            m,c=np.polyfit((jj[hit]-j).astype(float),ii[hit],1)
            if abs(m)>1.7 or abs(c-(x+r)/2)>w*.92:break
            anchors.append((m,c))
        if len(anchors)!=2:continue
        (m,l),(p,t)=anchors
        if not sign*m>0 or not sign*p<0:continue
        yy=np.arange(start,end+1)
        f=(yy-start)/length
        # A quadratic Bezier with the measured tangent intersection
        # avoids the overshoot of a polynomial in y on tall balloons.
        middle=(t-l-p*length)/(m-p)
        if not 0<middle<length:continue
        cy=2*f*(1-f)*middle+f*f*length
        bx=l*(1-f)**2+2*f*(1-f)*(l+m*middle)+f*f*t
        cx=np.interp(yy-start,cy,bx)
        if cx.min()<x-.45*w or cx.max()>r+.45*w:continue
        target=white[yy]
        edge=(target.shape[1]-1-np.argmax(target[:,::-1],1)) if sign==1 else np.argmax(target,1)
        if np.mean((edge-cx)*sign>1)<.85:continue
        if not ((original[yy].max(2)<100)&target&(abs(np.arange(tile.shape[1])-cx[:,None])<w*.55)).any():continue
        # Sample the outside colour at each scanline. Only uniform,
        # brightly coloured artwork can back this interrupted white halo.
        samples=np.clip(edge[:,None]+sign*np.arange(3,8),0,tile.shape[1]-1)
        colors=np.median(tile[yy[:,None],samples],axis=1)
        bright=(np.ptp(colors,axis=1)>80)&(colors.max(1)>175)
        if bright.mean()<.83:continue
        # Continue the flat colour visible on the other side of the
        # balloon rather than stretching unrelated starbursts into stripes.
        flank=np.arange(start-span,start)
        opposite=np.rint(l+m*(flank-start)+sign*span).astype(int)
        if flank.min()<0 or opposite.min()<0 or opposite.max()>=tile.shape[1]:continue
        swatch=tile[flank,opposite]
        swatch=swatch[np.ptp(swatch,axis=1)>75]
        if len(swatch)<span*.52:continue
        tint=np.median(swatch,axis=0)
        if np.percentile(np.abs(swatch-tint),80)>18 or np.ptp(tint)<75:continue
        colors[:]=tint
        dx=sign*(np.arange(tile.shape[1])-cx[:,None])
        dist=dx/np.sqrt(1+np.gradient(cx)[:,None]**2)
        fringe=cv.dilate(np.uint8(target),np.ones((3,3),np.uint8))>0
        active=(target|(fringe&(tile[yy].min(2)>130)))&~guard[yy]&(dist>-2.8)
        if not active.any():continue
        outside=np.where((dist>0)[:,:,None],colors[:,None,:],255)
        tone=np.clip(abs(dist)-1.45,0,1)[:,:,None]
        repaired=np.uint8(outside*tone)
        patch=tile[yy]
        patch[active]=repaired[active]
        tile[yy]=patch
        for j,d,center,slope in ((start,-1,l,m),(end,1,t,p)):
            for k in range(1,span+1):
                row=j+d*k
                if not 0<=row<len(tile):break
                ix=sign*(np.arange(tile.shape[1])-center-slope*d*k)
                extra=(tile[row].min(1)>136)&(ix>3)&(ix<w*1.17)&~guard[row]
                if not extra.any():break
                halo=cv.dilate(np.uint8(extra)[None,:],np.ones((1,5),np.uint8))[0]>0
                tile[row,halo&(ix>3)&(tile[row].min(1)>115)&~guard[row]]=tint
        burst_edge(original,tile,guard,yy,dist,edge,sign,tint,h)
        page.paste(Image.fromarray(tile),q)
        a['_bridged']=True
        return
