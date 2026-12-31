"""Recover print colours by separating filled strokes from their neighbours."""
import numpy as np
import cv2 as cv
from PIL import Image

def css(v):
    return '#'+bytes(np.uint8(v)).hex().upper()

def near(a,c,limit):
    return cv.inRange(a,tuple(int(max(0,v-limit)) for v in c),tuple(int(min(255,v+limit)) for v in c))

def quantize(a):
    return (a.astype('int32')>>5)@np.array([64,8,1],dtype='int32')

def colours(a):
    h,w=a.shape[:2]
    pixels=a.reshape(-1,3)
    bins=quantize(pixels)
    weights=np.bincount(bins)
    tried=[]
    for j in np.argsort(-weights)[:16]:
        if weights[j]<.009*len(pixels):break
        c=np.median(pixels[bins==j],axis=0).astype('int16')
        if any(abs(c-p).max()<32 for p in tried):continue
        tried.append(c)
        m=near(a,c,39)
        density=m.mean()/255
        if not .025<density<.52:continue
        if np.r_[m[0],m[-1],m[:,0],m[:,-1]].mean()/255>density*.47:continue
        y,x=np.nonzero(m)
        if np.ptp(y)<.44*h or np.ptp(x)<.46*w:continue
        thickness=np.percentile(cv.distanceTransform(m,cv.DIST_L2,3)[y,x],92)/min(w,h)
        if not .015<thickness<.122:continue
        rad=max(2,round(.042*min(w,h)))
        edge=cv.dilate(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*rad+1,)*2))>m
        rim=a[edge]
        if len(rim)<40:continue
        idx=quantize(rim)
        other=np.median(rim[idx==np.bincount(idx).argmax()],0).astype('int16')
        support=np.mean(np.abs(rim-other).max(1)<52)
        yield c,m,other,support,density,thickness

def sample(tile):
    w,h=tile.size
    if min(w,h)<38 or max(w,h)<104 or w*h>600000:return
    a=np.asarray(tile)
    for c,m,rim,s,d,t in colours(a):
        if np.max(abs(c-rim))<114:continue
        if s>.39 and (min(c)>205 or np.ptp(c)>90) and (max(rim)<75 or np.ptp(rim)>135):
            # A dark contour occupies both sides of strokes but does not
            # reach the outside of the tile like the background.
            k=near(a,rim,50)
            fraction=k.mean()/255
            border=np.r_[k[0],k[-1],k[:,0],k[:,-1]].mean()/255
            if .05<fraction<.50 and border<.45*fraction and d>.075 and t>.024:
                return c,rim,m
        if np.ptp(c)>145 and d>.027 and t<.07 and max(c)>184:
            edge=np.vstack([a[0],a[-1],a[:,0],a[:,-1]])
            if (np.max(abs(edge-np.median(edge,0)),1)<45).mean()<.64:
                return c,None,m

def spot_title(pic,a,others,texture):
    """Thick, single-colour lettering over a dark photograph or dark stock."""
    x,y,r,b=q=a['box']
    w,h=r-x,b-y
    if (not 72<=h<=.38*pic.height or not 1.6*h<w<=800 or w<pic.width*.36
            or a.get('angle') or a.get('vertical') or len(a['source'])>18
            or not a.get('ko') or '\n' in a['ko']):return
    tile=np.asarray(pic.crop(q))
    for c,m,rim,s,d,t in colours(tile):
        if (not .18<d<.5 or s<.64 or t<.035 or np.ptp(c)<46 or c.max()<145
                or rim.max()>66 or c.min()<rim.max()+32):continue
        # Extend to nearby brush tips outside the OCR rectangle, never into
        # another title, protected object or caption.
        pad=max(5,round(h*.16))
        l,u,e,v=rect=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
        patch=np.asarray(pic.crop(rect))
        # Include broken tips and antialiased edges blended toward the stock.
        seed=near(patch,c,48)
        raw=seed.copy()
        for opacity in (.72,.51):
            raw|=near(patch,rim+(c-rim)*opacity,31)
        count,ids,stats,_=cv.connectedComponentsWithStats(raw)
        hits=np.bincount(ids[y-u:b-u,x-l:r-l].ravel(),minlength=count)
        keep=(hits>.20*stats[:,4])
        keep &= np.bincount(ids[seed>0],minlength=count)>0
        keep[0]=False
        hole=cv.dilate(np.uint8(keep[ids])*255,np.ones((5,5),np.uint8))
        for g,j,k,f in others:
            if g>=e or j>=v or k<=l or f<=u:continue
            piece=hole[max(0,j-u):f-u,max(0,g-l):k-l]
            if np.count_nonzero(piece)>.002*hole.size:return
            piece[:]=0
        ring=cv.dilate(hole,np.ones((5,5),np.uint8))>hole
        if not ring.any() or (near(patch,c,65)[ring]>0).mean()>.015:continue
        fill=cv.inpaint(patch,hole,4,cv.INPAINT_NS)
        fill=texture.apply(rect,hole,fill)
        panel=Image.fromarray(np.where(hole[:,:,None]!=0,fill,patch))
        style=dict(a,role='title',bold=True,dense=True,auto_margin=False,
                   ink=css(c),outline='',single_line=True)
        return rect,panel,Image.fromarray(hole),style

def panel(tile,a,ts):
    import multitone
    mixed=multitone.paint(tile,a,ts)
    if mixed is not None:return mixed
    w,h=tile.size
    if w<1.34*h and h<2.1*w:return
    estimate=sample(tile)
    if estimate is None:return
    c,rim,m=estimate
    if rim is not None and max(rim)<75 and h>w:return
    if rim is None and not (np.ptp(c)>160 and np.argmax(c)!=2 and w>1.9*h):return
    if rim is not None and h>2.1*w:return
    z=dict(a,ink=css(c),outline=css(rim) if rim is not None else '',bold=True,role='title',single_line=True)
    if rim is None:
        # Low-opacity colour fringes around narrow strokes and their shadow.
        arr=np.asarray(tile)
        mask=cv.dilate(near(arr,c,94),np.ones((11,11),np.uint8))
        if (mask>0).mean()>.34:return
        raw=cv.inpaint(arr,mask,3,cv.INPAINT_NS)
        panel=Image.fromarray(raw)
        _,_,cw,ch=cv.boundingRect(m)
        ts.paste_letters(panel,z,ts.fit_layer(z,cw,min(h,ch+2)))
        return panel
    return ts.clean(tile,z,ts.fit_layer(z,w,h))

def lettering_rows(pic,rows):
    """A recognizer can concatenate sibling columns, then read the last again."""
    import re
    if not 2<=len(rows)<=24:return rows
    columns=[]
    for i,(box,s,lang) in enumerate(rows):
        if lang!='일본어' or not re.fullmatch('[ぁ-ヺ一-鿿々]{3,30}',s):continue
        x,y,r,b=box
        w,h=r-x,b-y
        if not (0<=x<r<=pic.width and 0<=y<b<=pic.height and w>=38 and 2.45*w<h and w*h<400000):continue
        columns.append((i,x,y,w,h,s))
    updated=list(rows)
    for i,x,y,w,h,s in columns:
        for j,l,t,u,v,tail in columns:
            if not (x-l>2*w and .80*w<u<1.25*w and len(s)>len(tail)+1 and s.endswith(tail)):continue
            if not .63<h/((len(s)-len(tail))*w)<1.25 or h/(len(s)*w)>.62:continue
            if not .75<h/(len(s)-len(tail))/(v/len(tail))<1.32:continue
            a=next(colours(np.asarray(pic.crop(rows[i][0]))),None)
            z=next(colours(np.asarray(pic.crop(rows[j][0]))),None)
            if not a or not z or np.ptp(a[0])<70 or np.max(abs(a[0]-z[0]))>23:continue
            if min(a[4],z[4])<.10:continue
            # Count the actual separated blocks of ink including a clipped top.
            def count(m,span):
                seq=(m>0).mean(1)>.04
                runs=np.flatnonzero(np.diff(np.r_[False,seq,False])).reshape(-1,2)
                return sum(b-y>.25*span for y,b in runs)
            if count(a[1],w)!=len(s)-len(tail) or count(z[1],u)!=len(tail):continue
            updated[i]=(rows[i][0],s[:-len(tail)],rows[i][2])
            break
    return updated

def standing(pic,a,other,ts):
    """Trace upright, coloured type until the actual end of the column."""
    import re
    x,y,r,b=a['box']
    w,h=r-x,b-y
    if (not 35<=w<=220 or not 2.1*w<h<=12*w or w*h>480000
            or not re.fullmatch('[ぁ-ヺ一-鿿々ー　 ]{2,16}',a['source'])):return
    tile=pic.crop(a['box'])
    primary=next(colours(np.asarray(tile)),None)
    if not primary:return
    c,core,rim,s,d,t=primary
    if not (.11<d<.48 and np.ptp(c)>83 and max(c)>170 and .02<t<.11):return
    bx,by,bw,bh=cv.boundingRect(core)
    if bw<.53*w or bh<.72*h:return
    if abs(len(a['source'])*bw/h-1)>.42:return
    bounds=[x,y,r,b]
    # Follow matching colour beyond a cut-off first or last glyph. Stop
    # at the first empty gap instead of consuming the adjacent line.
    for edge,k in [(1,-1),(3,1)]:
        if edge==1 and by>4 or edge==3 and by+bh<h-4:continue
        start=bounds[edge]
        end=min(pic.height,max(0,start+k*w))
        if start==end:continue
        raw=np.asarray(pic.crop((x,min(start,end),r,max(start,end))))
        seq=(near(raw,c,53)>0).sum(1)[::k]
        known=np.flatnonzero(seq>.053*w)
        if not len(known) or known[0]>4:continue
        gaps=np.flatnonzero(np.diff(known)>.15*w)
        length=int(known[gaps[0] if gaps.size else -1])+4
        bounds[edge]=max(0,min(pic.height,start+length*k))
    if any(ts.overlap(bounds,q) for q in other):return
    arr=np.asarray(pic.crop(bounds))
    support=near(arr,c,78)
    limit=cv.dilate(support,np.ones((7,7),np.uint8))
    # Only recover a dark rim which closely follows the coloured stroke.
    dark=arr.max(2)<81
    edge=(limit>0)&(support==0)
    outlined=edge.any() and dark[edge].mean()>.24 and dark.mean()<.22
    if outlined:
        support[dark&(limit>0)]=255
    erase=cv.dilate(support,np.ones((5,5),np.uint8))
    if (erase>0).mean()>.72:return
    panel=Image.fromarray(cv.inpaint(arr,erase,3,cv.INPAINT_NS))
    z=dict(a,role='title',vertical=True,ink=css(c),outline='#161421' if outlined else '',one_column=True)
    ts.paste_letters(panel,z,ts.fit_layer(z,*panel.size))
    return tuple(bounds),panel
def restore_chevron(pic,image,q,text):
    """Restore a separate arrow at a button edge only in unoccupied space."""
    x,y,r,b=q
    h=b-y
    if (not 10<=h<=65 or r-x<5*h or not 0<=x<r<=pic.width or not 0<=y<b<=pic.height
            or str(text).rstrip().endswith(('>','〉','›','»','→','▶'))):return
    crop=pic.crop((r-2*h,y,r,b))
    rgb=np.asarray(crop)
    if (rgb.min(2)>216).mean()<.55:return
    _,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(rgb.max(2)<125))
    for i,(l,t,w,d,_) in enumerate(stats[1:],1):
        if not (l>h and .37*d<w<.83*d and d>=.53*h and abs(t+.5*d-.5*h)<.17*h):continue
        if np.any(labels[:,l+w:]) or np.any(labels[:,l-h//4:l]):continue
        line=labels[t:t+d,l:l+w]==i
        mid=line.sum(1)
        if not mid.all():continue
        center=(line@np.arange(w))/mid
        expected=np.abs(np.linspace(-1,1,d))
        if np.ptp(center)<.44*w or np.corrcoef(center,expected)[0,1]>-.91:continue
        box=(int(r-2*h+l-1),y,r,b)
        if np.asarray(image.crop(box)).min()<178:continue
        image.paste(pic.crop(box),box)
