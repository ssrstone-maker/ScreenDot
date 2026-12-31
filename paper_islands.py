"""Follow the physical paper of a label when several ink colours touch."""
import cv2 as cv
import numpy as np
import letter_pass
from PIL import Image

def smooth(src,paper,radius):
    weight=np.float32(paper)
    mass=cv.GaussianBlur(weight,(0,0),radius)
    color=cv.GaussianBlur(src*weight[:,:,None],(0,0),radius)
    color/=np.maximum(mass[:,:,None],.001)
    color[mass<.01]=np.median(src[paper],0)
    return np.uint8(np.clip(color,0,255))

def bright_stock(pic,regions,protected,claimed):
    """Isolate dark lettering on bright coloured card without erasing adjacent line art."""
    import api_typeset as ts
    if pic.width*pic.height>2300000:return
    ids=[i for i,a in enumerate(regions) if i not in claimed and a.get('auto_margin')
         and a.get('role') in ('title','effect','logo','caption') and not a['outline']
         and not ts.preserve(a) and max(ts.color(a['ink']) or (255,))<112 and a['angle']==0]
    if len(ids)<2 or not any(regions[i]['role']=='effect' for i in ids):return
    src=np.asarray(pic)
    paper=np.float32(np.median(src[::3,::3],axis=(0,1)))
    if paper.max()<200 or np.ptp(paper)<96:return
    stock=abs(src-paper).max(2)<58
    if stock.mean()<.41:return
    dark=(src.max(2)<139)
    n,labels,st,_=cv.connectedComponentsWithStats(np.uint8(dark))
    left,top,width,height,size=st.T
    frame=(width>pic.width*.39)&(height>pic.height*.34)
    frame[0]=False
    if not frame.any():return
    paper_mask=cv.inRange(src,(199,199,199),(255,255,255))
    _,white,ws,_=cv.connectedComponentsWithStats(paper_mask)
    for i in ids:
        a=regions[i]
        l,t,r,b=a['box']
        w,h=r-l,b-t
        if not (0<=l<r<=pic.width and 0<=t<b<=pic.height and min(w,h)>=9):continue
        if any(ts.overlap(a['box'],q) for q in protected):continue
        cut=np.s_[t:b,l:r]
        counts=np.bincount(labels[cut].flatten(),minlength=n)
        take=(counts>.81*size)&~frame&(height<1.12*h)&(width<w)
        take[0]=False
        core=take[labels]
        if not .044*w*h<core.sum()<.56*w*h or take.sum()<3:continue
        if a['role']=='title' and w>h*2.7 and ws.shape[0]>1:
            j=1+np.bincount(white[cut].flatten(),minlength=len(ws))[1:].argmax()
            field=np.uint8(white==j)
            if field[cut].mean()<.32 or ws[j,2]<.72*w:continue
            shell=cv.findContours(field,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
            interior=cv.drawContours(np.zeros_like(field),shell,-1,1,-1)
            if interior[core].mean()<.92 or not cv.dilate(interior,np.ones((5,5),np.uint8))[frame[labels]].any():continue
            import paper_layout
            slot=paper_layout.inside_rect(interior[cut],(w//2,h//2))
            if not slot or slot[2]-slot[0]<.52*w:continue
            x,y,u,v=slot
            rect=(l+x,t+y,l+u,t+v)
            tone=np.median(src[white==j],axis=0)
            mask=(interior>0)&(cv.dilate(np.uint8(core),np.ones((5,5),np.uint8))>0)
            mask&=~frame[labels]
        elif stock[cut].mean()>.39:
            tone=paper
            labels_under=[p['box'] for k,p in enumerate(regions) if i!=k and p['role'] in ('caption','logo')
                          and ts.overlap(a['box'],p['box']) and p['box'][1]>t+.7*h]
            end=min([b]+[q[1] for q in labels_under])
            if a['role']=='effect':
                if not a['vertical'] or h<1.7*w or core.sum()<.085*w*h:continue
                # Leave smaller adjacent credits beneath the effect in place.
                for x,y,u,v in labels_under:
                    take[np.unique(labels[y:v,x:u])]=False
                core=take[labels]
            elif h>max(24,pic.height*.15) or w<h:continue
            active=cv.dilate(np.uint8(core),np.ones((3,3),np.uint8))
            contours=cv.findContours(active,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
            mask=cv.drawContours(active,contours,-1,1,-1)>0
            mask&=~frame[labels]
            if (mask&~stock&~core).sum()>.24*w*h:continue
            mask&=~(frame[labels]|(dark&~core))
            rect=l,t,r,end
            if a['vertical']:
                top_edge=t+round(.057*h)
                safe=cv.dilate(np.uint8(frame[labels]),np.ones((3,3),np.uint8))[top_edge:end,l:r]
                eligible=np.flatnonzero(~safe.any(0))
                if len(eligible)<w*.40:continue
                line=max(np.split(eligible,np.flatnonzero(np.diff(eligible)>1)+1),key=len)
                if len(line)<w*.40:continue
                rect=(l+int(line.min()),top_edge,l+int(line.max())+1,end)
            if a['role']=='effect':
                # Fill pale holes within the letter outline with sampled
                # stock. Do not draw across the rim outside the glyph.
                darkfill=dark&~frame[labels]
                extra=darkfill&~core&(cv.dilate(np.uint8(core),np.ones((7,7),np.uint8))>0)
                tiny=(size[labels]<.004*w*h)&(labels!=0)
                mask|=extra&tiny
        else:continue
        x,y,u,v=cv.boundingRect(np.uint8(mask))
        if not u or not v:continue
        for L,T,R,B in protected:mask[T:B,L:R]=False
        panel=pic.crop((x,y,x+u,y+v))
        stamp=Image.fromarray(np.uint8(mask[y:y+v,x:x+u])*255)
        panel.paste(tuple(map(int,tone)),(0,0,u,v),stamp)
        yield i,rect,dict(a,box=rect,bold=True,align='center',one_column=a['vertical']),((x,y,x+u,y+v),panel,stamp)

def fragments(pic,a,others,render):
    """Recover short lines, each printed on its own patch of light paper."""
    import api_typeset as ts
    if (not a.get('auto_margin') or a.get('role') not in ('text','caption','dialogue')
            or a.get('vertical') or a.get('outline') or abs(a['angle'])>34):return
    words=[s.strip() for s in a['ko'].splitlines() if s.strip()]
    if not 2<=len(words)<=5 or max(map(len,words))>12:return
    x,y,r,b=a['box']
    w,h=r-x,b-y
    dye=ts.color(a['ink'])
    if not (dye and np.ptp(dye)>65 and 52<=w<=720 and 44<=h<=450 and w>.8*h
            and 0<=x<r<=pic.width and 0<=y<b<=pic.height):return
    if any(ts.overlap(a['box'],q)>.12*w*h for q in others):return
    p=h//4
    l,t,u,v=rect=max(0,x-p),max(0,y-p),min(pic.width,r+p),min(pic.height,b+p)
    rgb=np.asarray(pic.crop(rect))
    dist=np.max(abs(rgb-np.float32(dye)),2)
    core=(dist<73)&(np.ptp(rgb,2)>57)
    ly,lx=np.indices(core.shape)
    core&=(lx>=x-l-3)&(lx<r-l+5)&(ly>=y-t-5)&(ly<b-t+4)
    stock=(rgb.min(2)>193)&(np.ptp(rgb,2)<57)
    if not .047*w*h<core.sum()<.43*w*h or not .12<stock.mean()<.64:return
    rim=cv.dilate(np.uint8(core),np.ones((5,5),np.uint8))>0
    if not (rim&~core).any() or stock[rim&~core].mean()<.43:return
    k=np.radians(a['angle'])
    xx=lx*np.cos(k)+ly*np.sin(k)
    yy=ly*np.cos(k)-lx*np.sin(k)
    origin=yy.min()
    rows=np.int32(np.round(yy-origin))
    count=np.bincount(rows[core])
    dense=np.flatnonzero(count>max(1,.023*w))
    if not len(dense):return
    lines=np.split(dense,np.flatnonzero(np.diff(dense)>max(2,h*.027))+1)
    lines=[z for z in lines if len(z)>.31*h/len(words)]
    groups=[]
    if len(lines)==len(words):
        groups=[core&(rows>=line.min()-1)&(rows<=line.max()+1) for line in lines]
    else:
        # A long diagonal line may occupy the same row as the previous
        # one. Assign whole connected strokes by their projected centre.
        _,ids,st,centres=cv.connectedComponentsWithStats(np.uint8(core))
        reliable=st[:,4]>.002*w*h
        reliable[0]=False
        offsets=centres[:,1]*np.cos(k)-centres[:,0]*np.sin(k)
        levels=np.sort(offsets[reliable])
        if len(levels)<2*len(words):return
        edges=np.sort(np.argsort(np.diff(levels))[-(len(words)-1):])
        if np.diff(levels)[edges].min()<.30*h/len(words):return
        means=np.array([np.median(g) for g in np.split(levels,edges+1)])
        if np.diff(means).max()>1.7*np.diff(means).min():return
        membership=np.argmin(abs(offsets[:,None]-means[None,:]),axis=1)
        groups=[core&(membership[ids]==idx) for idx in range(len(words))]
    styles=[]
    covered=np.zeros_like(core)
    for group,word in zip(groups,words):
        if group.sum()<.005*w*h:return
        line=np.unique(rows[group])
        covered|=group
        lo,hi=np.percentile(xx[group],[1,99])
        mid=(lo+hi)/2
        row=origin+np.mean([line.min(),line.max()])
        cx,cy=mid*np.cos(k)-row*np.sin(k),mid*np.sin(k)+row*np.cos(k)
        if hi-lo<.17*w:return
        style=dict(a,ko=word,bold=True,align='center',single_line=True,rows=1,angle=0)
        styles.append((style,int(hi-lo+2),len(line)+1,cx,cy))
    if covered.sum()<.94*core.sum():return
    # Leave neighbouring artwork and corners of the paper exactly intact.
    edge=cv.dilate(np.uint8(core),np.ones((7,7),np.uint8))>0
    mix=(255-rgb.astype(float))@(255-np.float32(dye))
    mix/=np.sum((255-np.float32(dye))**2)
    residual=abs(255-rgb.astype(float)-mix[:,:,None]*(255-np.float32(dye))).max(2)
    mask=edge&((dist<123)|(residual<92))
    mask|=rim&stock
    panel=Image.fromarray(np.where(mask[:,:,None],smooth(rgb,stock,4),rgb))
    for style,W,H,cx,cy in styles:
        for f in (1,.9,.8,.7):
            layer=render(style,round(W*f),round(H*f))
            layer=layer.rotate(-a['angle'],expand=True,resample=Image.Resampling.BICUBIC)
            i,j=round(cx-layer.width/2),round(cy-layer.height/2)
            sl=np.s_[j:j+layer.height,i:i+layer.width]
            good=(mask|stock)[sl]
            text=np.asarray(layer.getchannel('A'))>48
            if good.shape!=text.shape or (text&~good).sum()>.025*text.sum():continue
            letter_pass.place(render,panel,layer,(i,j))
            mask[sl]|=np.asarray(layer.getchannel('A'))>0
            break
        else:return
    for L,T,R,B in others:
        if L<u and R>l and T<v and B>t:
            if mask[max(0,T-t):B-t,max(0,L-l):R-l].any():return
    return rect,panel,Image.fromarray(np.uint8(mask)*255)
