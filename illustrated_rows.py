"""Derive the lettering mask from repeated pigments in illustrated headings."""
import numpy as np
import cv2 as cv
from PIL import Image
import press_ink

def grow(mask,r):
    return cv.dilate(np.uint8(mask),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))>0

def faint_rows(pic,regions,claims,protected):
    """A dim background message can continue next to an opaque UI heading.
    Keep both runs even where their bounding rectangles intersect.
    """
    import api_typeset as ts
    for i,s in enumerate(regions):
        if (i in claims or not s.get('auto_margin') or s.get('role')!='dialogue' or
                s['vertical'] or s['angle'] or len(s['source'].strip())>2 or ts.preserve(s)):continue
        l,t,r,b=s['box']
        w,h=r-l,b-t
        if not 9<=h<=48 or not .67*h<=w<=2.3*h or len(s['ko'])>3:continue
        if not (0<=l<r<=pic.width and 0<=t<b<=pic.height):continue
        for j,a in enumerate(regions):
            x,y,u,v=a['box']
            if (j in claims or a.get('role')!='dialogue' or a['vertical'] or a['angle']
                    or a['ink']!=s['ink'] or not a.get('auto_margin') or ts.preserve(a)
                    or not .8*h<v-y<1.28*h or abs(l-x)>h*.4 or not 0<t-v<h or u-x<6*w):continue
            if not (0<=x<u<=pic.width and 0<=y<v<=pic.height):continue
            heads=[z for z in regions if z.get('role')=='title' and r-w*.35<z['box'][0]<r
                and z['box'][1]<=t and z['box'][3]>=b and z['box'][3]-z['box'][1]>h*1.7
                and min(ts.color(z['ink']) or (0,))>=191]
            if len(heads)!=1:continue
            edge=heads[0]['box'][0]
            boxes=[a['box'],(l,t,edge-1,b)]
            if edge-l<.63*w or any(ts.overlap(rect,q) for rect in boxes for q in protected):continue
            if any(ts.overlap(rect,z['box']) for k,z in enumerate(regions) if k not in (i,j)
                   for rect in boxes):continue
            layers=[]
            for rect,k,z in zip(boxes,(j,i),(a,s)):
                rgb=np.asarray(pic.crop(rect))
                tone=rgb.mean(2)
                if (np.ptp(tone)>34 or np.ptp(tone)<5 or tone.max()>108 or
                        (tone<np.median(tone)-4).mean()<.025):break
                layer=np.repeat(np.percentile(rgb,92,axis=1)[:,None,:],rgb.shape[1],axis=1)
                style=dict(z,ink='#C6C6C6',bold=True,align='left',single_line=True,box=rect)
                layers.append((rect,k,style,Image.fromarray(np.uint8(layer))))
            if len(layers)==2:
                yield layers
                break


def tighten_note(pic,q,vertical):
    """Trace disconnected ink in a blank margin without using the arrow as type."""
    x,y,r,b=q
    w,h=r-x,b-y
    if not 19<=min(w,h)<=120 or max(w,h)>360:return
    pad=round(min(w,h)*.6)
    l,t,u,v=rect=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    arr=np.asarray(pic.crop(rect))
    paper=np.median(arr.reshape(-1,3),0)
    if min(paper)<178 or (np.max(abs(arr-paper),2)<16).mean()<.59:return
    dark=np.uint8(arr.max(2)<164)
    n,labels,st,_=cv.connectedComponentsWithStats(dark)
    if n>150:return
    dx,dy,cw,ch,size=st.T
    hits=np.bincount(labels[y-t:b-t,x-l:r-l].flatten(),minlength=n)
    selected=(size>3)&(hits>.92*size)&(dx>0)&(dy>0)&(dx+cw<u-l)&(dy+ch<v-t)
    selected[0]=False
    if vertical:
        selected&=(cw<.67*w)&(ch<.42*h)
        # A narrow final stroke can run beyond a short OCR box.
        if not selected.any():return
        cx=np.median((dx+cw*.5)[selected])
        selected|=((size>5)&(cw<.19*w)&(ch<.56*h)&(hits>0)&(dy+ch<v-t)
                  &(abs(dx+cw*.5-cx)<.17*w))
    if selected.sum()<3:return
    core=selected[labels]
    xx,yy,ww,hh=cv.boundingRect(np.uint8(core))
    if not .071<core.sum()/(ww*hh)<.48:return
    if vertical:
        if not 1.38*ww<hh<8*ww or ww>.74*w or hh<.43*h:return
    elif not .60*w<ww<=w or ww<2.35*hh or hh<.43*h:return
    if (dark*(~core))[yy:yy+hh,xx:xx+ww].sum()>.032*core.sum():return
    ink=arr[core]
    rect2=(l+xx,t+yy,l+xx+ww,t+yy+hh)
    return rect2,press_ink.css(np.percentile(ink,18,axis=0)),rect,core

def caption_patch(pic,a,others,ts):
    import re
    x,y,r,b=a['box']
    w,h=r-x,b-y
    if (a.get('angle') or a.get('vertical') or not re.fullmatch('[ぁ-ヺー]{2,9}',a['source'])
          or not re.fullmatch('[가-힣 ]{1,10}',a['ko']) or len(others)>8):return
    vertical=h>w
    if not vertical and w<1.8*h:return
    if vertical and (w>68 or h>130 or h<1.2*w):return
    result=tighten_note(pic,a['box'],vertical)
    if result is None:return
    box,color,rect,core=result
    l,t,u,v=rect
    X,Y,R,B=box
    if not vertical and min(X-x,r-R)<5:return
    if vertical and (X-x<3 or r-R<3):return
    if any(ts.overlap(box,o) for o in others):return
    raw=np.asarray(pic.crop(rect))
    mask=grow(core,2)
    bg=np.median(raw[grow(core,4)&~mask],0)
    if min(bg)<166:return
    guard=(raw.max(2)<164)&~core
    mask&=~grow(guard,1)
    panel=raw.copy()
    panel[mask]=bg
    panel=Image.fromarray(panel)
    style=dict(a,ink=color,outline='',role='effect' if vertical else 'caption',
                single_line=True,bold=True,vertical=vertical,align='center')
    layer=ts.fit_layer(style,R-X+(5 if vertical else 2),B-Y+1)
    at=(X+R-layer.width)//2-l,(Y+B-layer.height)//2-t
    panel.paste(layer,at,layer)
    # Undo the old, larger OCR patch, leaving other lines untouched.
    owned=Image.fromarray(np.uint8(grow(core,4))*255)
    owned.paste(255,(x-l,y-t,r-l,b-t))
    for i,j,k,d in others:
        if i<u and k>l and j<v and d>t:
            owned.paste(0,(max(0,i-l),max(0,j-t),min(k,u)-l,min(d,v)-t))
    return rect,panel,owned

def pigment(tile):
    for c,m,rim,s,d,t in press_ink.colours(tile):
        if max(c)<92 and min(rim)>224 and s>.49 and d>.235:
            if (tile.min(2)>220).mean()<.65:return c,rim,'outlined'
        if np.ptp(c)>155 and c.max()>177 and .018<d<.21 and t<.068 and max(rim)<130:
            return c,rim,'bright'
        if max(c)<80 and s>.50 and rim.max()>148 and .074<d<.30 and t>.019:
            return c,rim,'plain'

def matching_edges(pic,boxes):
    """Look for matched runs of broad, outlined colour at opposite edges."""
    if len(boxes)!=2 or max(pic.size)>3500:return
    items=[]
    for x,y,r,b in boxes:
        if not 0<=x<r<=pic.width or not 0<=y<b<=pic.height:return
        w,h=r-x,b-y
        s=min(w,h)
        if s<43 or max(w,h)<3*s or max(w,h)>12*s:return
        vertical=h>w
        dim=pic.width if vertical else pic.height
        center=(r+x if vertical else b+y)*.5/dim
        if .185<center<.815:return
        raw=np.asarray(pic.crop((x,y,r,b)))
        color=next(iter(press_ink.colours(raw)),None)
        if not color:return
        c,m,rim,score,d,thin=color
        if (np.ptp(c)<34 or np.mean(c)<96 or score<.21 or not .12<d<.49):return
        core=np.max(abs(raw.astype('int16')-c),2)<43
        edge=grow(core,3)&~core
        if (edge&(raw.max(2)<114)).sum()<.14*edge.sum():return
        pad=round(s*.22)
        rect=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
        tile=np.asarray(pic.crop(rect))
        mask=np.max(abs(tile.astype('int16')-c),2)<43
        if vertical:mask=mask.T
        ix=np.where(mask.sum(0)>.07*s)[0]
        iy=np.where(mask.sum(1)>.07*s)[0]
        if not len(iy):return
        iy=max(np.split(iy,np.where(np.diff(iy)>max(4,.048*s))[0]+1),key=len)
        if len(ix)<.43*max(w,h) or len(iy)<.4*s:return
        l,t,u,v=rect
        a0,a1=l+int(ix[0]),l+int(ix[-1])+1
        b0,b1=t+int(iy[0]),t+int(iy[-1])+1
        if vertical:
            a0,a1=l+int(iy[0]),l+int(iy[-1])+1
            b0,b1=t+int(ix[0]),t+int(ix[-1])+1
        margin=max(5,round(.07*s))
        bounds=max(l,a0-margin),max(t,b0-margin),min(u,a1+margin),min(v,b1+margin)
        items.append((bounds,c,vertical,center))
    (_,c,v,j),(_,e,w,k)=items
    if v==w and abs(j-k)>.63 and abs(c.astype('int16')-e).max()<31:return items

def matched_paint(pic,regions,ts):
    pair=matching_edges(pic,[a['box'] for a in regions])
    if not pair:return
    labels=[dict(a,role='title',angle=0,box=q,ink=press_ink.css(c),outline='#17141A',
                 bold=True,vertical=v,auto_margin=True,align='center')
            for a,(q,c,v,_) in zip(regions,pair)]
    result,issues=ts.compose(pic,labels,[])
    if not issues:return result

def split_read(pic,rows):
    """Do not translate a trailing column twice when OCR read across the page."""
    if len(rows)!=2:return rows
    i,j=sorted(range(2),key=lambda k:-rows[k][0][0])
    (x,y,r,b),s,lang=rows[i]
    (l,t,u,v),ending,_=rows[j]
    if (lang!='일본어' or x<=u or len(ending)<3 or len(ending)+2>len(s)
            or not s.endswith(ending) or any(z.isspace() for z in s)
            or b-y<3*(r-x) or v-t<3*(u-l)):return rows
    # Require the shortened reading to agree with the physical cell pitch
    # measured in the other column. A repeated phrase can be intentional.
    pitch=(v-t)/len(ending)
    if abs((b-y)/(len(s)-len(ending))/pitch-1)>.24 or (b-y)/len(s)>.74*pitch:return rows
    if not matching_edges(pic,[q for q,_,_ in rows]):return rows
    out=list(rows)
    out[i]=(rows[i][0],s[:-len(ending)],lang)
    return out

def paint(pic,regions,ts):
    import surface,multitone
    if not 2<=len(regions)<=9:return
    if len(regions)==2:
        matched=matched_paint(pic,regions,ts)
        if matched is not None:return matched
    plan=[]
    for a in regions:
        x,y,r,b=a['box']
        w,h=r-x,b-y
        if (not 40<=h<=.24*pic.height or not 1.75*h<w<=1100 or w*h>300000
                or not 2<=len(a['source'])<=19 or '\n' in a['ko'] or a['angle'] or a['vertical']
                or a.get('role')=='effect'):return
        if any(min(r,u)-max(x,l)>0 and min(b,v)-max(y,t)>.21*h
               for z in regions if z is not a for l,t,u,v in [z['box']]):return
        p=round(.19*h)
        l,t,u,v=rect=max(0,x-p),max(0,y-p),min(pic.width,r+p),min(pic.height,b+p)
        tile=np.asarray(pic.crop(a['box']))
        style=pigment(tile)
        if not style:
            # For varied dark colours retain each character's ink.
            if w<2.6*h:return
            rect=max(0,x-p),max(0,y-5),min(pic.width,r+p),min(pic.height,b+5)
            panel=multitone.paint(pic.crop(rect),a,ts)
            if panel is None:return
            plan.append((rect,panel,None,None))
            continue
        c,rim,mode=style
        raw=np.asarray(pic.crop(rect))
        if mode=='outlined':
            fg=raw.max(2)<118
        elif mode=='plain':
            fg=(raw.max(2)<min(132,max(c)+85))&(raw[:,:,np.argmax(rim)]<.72*max(rim))
        else:
            fg=(press_ink.near(raw,c,96)>0)&(np.ptp(raw,axis=2)>91)
        n,cc,stats,_=cv.connectedComponentsWithStats(np.uint8(fg))
        hits=np.bincount(cc[y-t:b-t,x-l:r-l].ravel(),minlength=n)
        keep=(hits>=.48*stats[:,4])&(hits>=3)
        if mode=='bright':
            # Detached voicing marks and fine tips can sit just outside
            # both ends of the OCR line.
            keep|=(stats[:,4]>=4)&(stats[:,3]<.42*h)&(stats[:,1]>=y-t)&(stats[:,1]+stats[:,3]<=b-t)
        keep[0]=False
        core=keep[cc]
        if core.sum()<.85*fg[y-t:b-t,x-l:r-l].sum():return
        dx,dy,cw,ch=cv.boundingRect(core.astype('uint8'))
        if cw<.56*w or ch<.36*h:return
        outline=''
        mask=grow(core,max(2,round(.043*h)))
        if mode=='outlined':
            mask|=grow(core,round(.083*h))&(raw.min(2)>115)
            # The outer keyline often repeats the dark centre stroke.
            edge=grow(core,round(.092*h))&(raw.max(2)<103)
            mask|=grow(edge,1)
            outline=press_ink.css(rim)
        if mode=='bright':
            # Recover partially transparent fine strokes against dark ink.
            vector=np.float32(c-rim)
            diff=raw.astype('float32')-rim
            alpha=(diff@vector)/(vector@vector)
            faded=(np.max(abs(diff-alpha[:,:,None]*vector),2)<55)&(alpha>.24)
            mask|=grow(faded&grow(core,round(.16*h)),3)
            shade=(press_ink.near(raw,rim,64)>0)&grow(core,round(.085*h))
            if np.ptp(rim)>35:mask|=shade
            else:mask&=raw.min(2)<155
            if (shade.sum()>.5*core.sum() and np.ptp(rim)>35):outline=press_ink.css(rim)
        if mask.mean()>(.76 if mode=='outlined' else .68):return
        style=dict(a,role='title',ink=press_ink.css(c),outline=outline,align='center',
                   single_line=True,bold=True,dense=True)
        top,bot=y,b
        for z in regions:
            if z is a:continue
            left,start,right,end=z['box']
            if min(right,r)<=max(x,left):continue
            if start<y and end>=y:top=max(top,(end+y)//2+3)
            if start>y and start<=b:bot=min(bot,(start+b)//2-3)
        layer=ts.fit_layer(style,min(w,cw+10),min(bot-top,ch+8))
        pos=x+(w-layer.width)//2,top+(bot-top-layer.height)//2
        plan.append((rect,None,mask,(layer,pos,mode)))
    if any(p is not None for _,p,_,_ in plan) and any(p is None for _,p,_,_ in plan):return
    out=pic.copy()
    texture=surface.TextureRepair(pic)
    groups=[]
    for rect,panel,mask,entry in plan:
        if panel is not None:
            out.paste(panel,rect)
            continue
        for group in groups:
            if any(ts.overlap(rect,q) for q,_ in group):
                group.append((rect,mask))
                break
        else:groups.append([(rect,mask)])
    for group in groups:
        boxes=[q for q,_ in group]
        l,t,r,b=rect=tuple(f(z) for f,z in zip((min,min,max,max),zip(*boxes)))
        mask=np.zeros((b-t,r-l),bool)
        for (x,y,u,v),m in group:
            mask[y-t:v-t,x-l:u-l]|=m
        raw=np.asarray(pic.crop(rect))
        hole=np.uint8(mask)*255
        fill=cv.inpaint(raw,hole,4,cv.INPAINT_NS)
        if mask.mean()>.33:
            fill=texture.apply(rect,hole,fill)
        out.paste(Image.fromarray(fill),rect,Image.fromarray(hole))
    for _,_,_,entry in plan:
        if entry:
            layer,pos,_=entry
            out.paste(layer,pos,layer)
    return out

def sloping_label(pic,a,ts):
    """Recover a row of enclosed letters between two slanted borders."""
    import press_ink as pi
    x,y,r,b=box=a['box']
    w,h=r-x,b-y
    if (not 19<=h<=110 or not 2.1*h<w<9*h or a.get('angle') or a.get('vertical')
            or not 3<=len(a['source'])<=12 or len(a['ko'])>17):return
    rgb=np.asarray(pic.crop(box))
    for light,_,ink,s,d,_ in pi.colours(rgb):
        if min(light)<213 or max(ink)>105 or s<.29:continue
        _,ids,stats,_=cv.connectedComponentsWithStats(pi.near(rgb,ink,45))
        l,t,cw,ch,n=stats.T
        borders=np.flatnonzero((cw>.79*w)&(ch<.64*h)&(n>.06*w*h))
        if len(borders)!=2 or t[borders[0]]>0 or max(t[borders]+ch[borders])<h:continue
        keep=(l>0)&(t>0)&(l+cw<w)&(t+ch<h)&(ch>=.27*h)&(cw>=.16*h)&(cw<.73*h)
        if not .74*len(a['source'])<=keep.sum()<=1.25*len(a['source']):continue
        core=keep[ids]
        sy,sx=np.nonzero(core)
        if np.ptp(sx)<.68*w:continue
        slope,offset=np.polyfit(sx,sy,1)
        if not .04<abs(slope)<.40:continue
        size=np.median(ch[keep])
        if np.max(abs(sy-sx*slope-offset))>.86*size:continue
        style=dict(a,ink=pi.css(ink),outline='#FFFFFF',role='logo',angle=0,
                   align='center',bold=True,single_line=True)
        layer=ts.fit_layer(style,int(np.ptp(sx))+3,round(size*1.38))
        angle=-np.degrees(np.arctan(slope))
        layer=layer.rotate(angle,expand=True,resample=Image.Resampling.BICUBIC)
        if layer.width>w+2 or layer.height>h+2:continue
        yy,xx=np.indices(core.shape)
        band=np.abs(yy-xx*slope-offset)<.76*size
        band&=(xx>=min(sx)-2)&(xx<=max(sx)+2)
        band&=~np.isin(ids,borders)
        # Estimate stock from pale unprinted intervals, excluding the
        # white keyline and the dark, enclosing frame.
        blank=band&(rgb.min(2)>139)&(rgb.min(2)<218)
        if blank.sum()<.07*band.sum():continue
        base=np.median(rgb[blank],axis=0)
        restored=rgb.copy()
        mask=band&(np.max(abs(rgb-base),2)>14)
        restored[mask]=base
        panel=Image.fromarray(restored)
        panel.paste(layer,((w-layer.width)//2,(h-layer.height)//2),layer)
        return panel

def metallic(pic,z,others,ts):
    """Separate a small warm highlight from a dark surface by green-channel contrast."""
    if (not z.get('auto_margin') or z['angle'] or z['outline']
            or z['role'] not in ('text','caption')):return
    x,y,r,b=z['box']
    w,h=r-x,b-y
    if not 5<=w<=25 or h<3.4*w or h>800 or min(x,y)<0 or r>pic.width or b>pic.height:return
    if any(ts.overlap(z['box'],p) for p in others):return
    l,t,u,v=rect=max(0,x-6),max(0,y-4),min(pic.width,r+6),min(pic.height,b+5)
    raw=np.asarray(pic.crop(rect))
    dye=ts.color(z['ink'])
    pix=raw.astype(float)
    body=pix[y-t:b-t,x-l:r-l]
    warm=(body[:,:,0]>body[:,:,2]+28)&(body[:,:,1]>109)&(body[:,:,1]>body[:,:,2]+13)
    if not .012<warm.mean()<.51:return
    if z.get('local') is not None:
        dye=np.percentile(body[warm],85,axis=0)
    if dye is None or not (dye[0]>=dye[1]-8 and dye[1]>dye[2]+32 and dye[1]>125):return
    if np.median(body[:,:,1])>103 or np.percentile(body[:,:,1],16)>70:return
    floor=np.percentile(pix[:,:,1],16,axis=1)
    contrast=pix[:,:,1]-floor[:,None]
    y0,x0=y-t,x-l
    region=np.zeros(contrast.shape,np.uint8)
    region[max(0,y0-1):b-t+1,max(0,x0-1):r-l+1]=1
    seed=(contrast>46)&(pix[:,:,0]-pix[:,:,2]>12)
    n,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(seed))
    dx,dy,ww,hh,area=stats.T
    hits=np.bincount(ids[region>0],minlength=n)
    keep=(hits>.60*area)&(hh<max(2.4*w,.49*h))&(ww<1.6*w)&(area>1)
    keep[0]=False
    core=keep[ids]
    if keep.sum()<3 or core.sum()<.036*w*h or np.ptp(np.nonzero(core)[0])<.59*h:return
    mask=grow(core,2)&(contrast>12)
    mask=grow(mask,1)&(region>0)
    for p in others:
        a,c,d,f=p
        if a<u and d>l and c<v and f>t:mask[max(0,c-t):f-t,max(0,a-l):d-l]=False
    if (mask&core).sum()<.92*core.sum():return
    # Adjacent credits cannot be used as a paint sample. Propagate from
    # clean gaps on the same row, or vertically through a fully inked row.
    safe=(contrast<14)&~grow(seed,1)
    if safe.mean()<.055:return
    rows=np.flatnonzero(safe.sum(1)>=2)
    if len(rows)<.23*h:return
    samples=np.array([np.median(pix[k,safe[k]],0) for k in rows])
    shade=np.stack([np.interp(np.arange(v-t),rows,c) for c in samples.T],axis=1)
    fill=cv.GaussianBlur(shade[:,None,:],(1,7),1.4)
    healed=np.where(mask[:,:,None],fill,pix).astype(np.uint8)
    style=dict(z,vertical=True,bold=True,align='center',ink=press_ink.css(tuple(map(int,dye))))
    if z.get('local') is not None:
        mask[y0:b-t,x0:r-l]=True
    return style,(rect,Image.fromarray(healed),Image.fromarray(np.uint8(mask)*255))

def contrast_column(pic,z,others,ts):
    """Recover a high-chroma column when the surrounding photo is complementary."""
    if z.get('angle') or z.get('outline') or not z.get('auto_margin'):return
    x,y,r,b=z['box']
    w,h=r-x,b-y
    if not (17<=w<=130 and 5*w<h<=1650 and len(z['source'])>=6
            and min(x,y)>=0 and r<=pic.width and b<=pic.height):return
    pad=min(21,w//2)
    l,t,u,v=rect=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    rgb=np.asarray(pic.crop(rect))
    body=rgb[y-t:b-t,x-l:r-l]
    tint=ts.color(z.get('ink'))
    if z.get('local') is not None:
        # Estimate the minority pigment that reverses the strongest
        # chromatic contrast on the sides of a printed column.
        edge=np.concatenate([rgb[:,:4],rgb[:,-4:]],1).reshape(-1,3)
        bg=np.median(body.reshape(-1,3),axis=0)
        if np.ptp(bg)<26:bg=np.median(edge,axis=0)
        if np.ptp(bg)<26:return
        diff=body[:,:,bg.argmin()].astype(float)-body[:,:,bg.argmax()]
        pixels=body[diff>76]
        if len(pixels)<.035*w*h:return
        tint=np.median(pixels,0)
    if tint is None or np.ptp(tint)<90:return
    hi,lo=np.argmax(tint),np.argmin(tint)
    contrast=rgb[:,:,hi].astype(float)-rgb[:,:,lo]
    if (contrast<0).mean()<.51 or (contrast>60).mean()>.34:return
    seed=(contrast>65)&(np.max(abs(rgb-np.float32(tint)),2)<86)
    _,ids,st,_=cv.connectedComponentsWithStats(np.uint8(seed))
    a,c,d,f,size=st.T
    hits=np.bincount(ids[y-t:b-t,x-l:r-l].flatten(),minlength=len(st))
    active=(hits>.56*size)&(size>=5)&(f<.3*h)
    active[0]=False
    if active.sum()<6:return
    core=active[ids]
    i,j,ww,hh=cv.boundingRect(np.uint8(core))
    if not .42*w<ww<1.5*w or hh<.75*h or core.sum()<.052*w*h:return
    if not .08<core.sum()/(ww*hh)<.48:return
    close=grow(core,3)&(contrast>14)
    mask=grow(close,max(2,min(5,ww//18)))
    if (mask[0]|mask[-1]).any():return
    dst=(l+i,t+j,l+i+ww,t+j+hh)
    for p in others:
        if ts.overlap(dst,p):return
    panel=cv.inpaint(rgb,np.uint8(mask),4,cv.INPAINT_NS)
    style=dict(z,box=dst,ink=press_ink.css(tuple(map(int,tint))),align='center',
               bold=True,vertical=True,one_column=True)
    local_bg=panel[mask].astype(float)@np.array([.299,.587,.114])
    luma=np.array(tint)@np.array([.299,.587,.114])
    if (abs(local_bg-luma)<61).mean()>.13:
        style['outline']=press_ink.css(tuple(map(int,np.percentile(panel[mask],14,axis=0))))
    if z.get('local') is not None:
        mask[:]=True
    for a,c,d,f in others:
        if d>l and a<u and f>t and c<v:mask[max(0,c-t):f-t,max(0,a-l):d-l]=False
    return style,(rect,Image.fromarray(panel),Image.fromarray(np.uint8(mask)*255))

def opposing_ink(pic,z,others,ts):
    """Use measured hue separation to keep faint painted strokes with solid ones."""
    if not z.get('auto_margin') or z.get('angle') or z.get('vertical'):return
    x,y,r,b=z['box']
    w,h=r-x,b-y
    if not 42<=h<=290 or not 3*w/32<h<w/3 or w*h>460000 or len(z['source'])<3:return
    p=h//3
    l,t,u,v=rect=max(0,x-p),max(0,y-p),min(pic.width,r+p),min(pic.height,b+p)
    rgb=np.asarray(pic.crop(rect))
    field=np.s_[y-t:b-t,x-l:r-l]
    hsv=cv.cvtColor(rgb,cv.COLOR_RGB2HSV)
    hue=hsv[:,:,0].astype(int)
    sat=hsv[:,:,1]
    bins=np.bincount(hue[sat>81],minlength=180)
    def peak(freq):return max(range(180),key=lambda i:sum(freq.take(range(i-7,i+8),mode='wrap')))
    bg=peak(bins)
    delta=abs((hue-bg+90)%180-90)
    stock=(delta<=13)&(sat>68)
    if stock.mean()<.52 or np.median(rgb[stock].max(1))<162:return
    bins[abs((np.arange(180)-bg+90)%180-90)<49]=0
    fg=int(bins.argmax())
    off=abs((hue-fg+90)%180-90)
    core=(off<=9)&(sat>110)
    if not .068<core[field].mean()<.49:return
    dye=np.median(rgb[field][core[field]],axis=0)
    if z.get('local') is None:
        ink=ts.color(z.get('ink'))
        if not ink or max(abs(dye-ink))>65:return
        rim=ts.color(z.get('outline'))
        if rim and max(abs(dye-rim))>110:return
    n,cc,st,_=cv.connectedComponentsWithStats(np.uint8((off<=10)&(sat>63)))
    hits=np.bincount(cc[field].ravel(),minlength=n)
    left,top,width,height,area=st.T
    near_line=(left>x-l-3)&(left+width<r-l+3)&(top>y-t-h*.26)&(top+height<b-t+h*.26)
    take=((hits>.48*area)|(near_line&(width>.26*h)))&(area>.001*w*h)&(width<.45*w)
    take[0]=False
    if take.sum()<3:return
    seed=take[cc]
    if np.sum(core[field]&~seed[field])>.016*w*h:return
    X,Y,W,H=cv.boundingRect(np.uint8(seed))
    if W<.83*w or H<.47*h or H>1.4*h:return
    adjacent=grow(seed,max(5,H//8))
    # Keep adjacent saturated line art of a third hue.
    other=(off>11)&(delta>18)&(sat>75)
    _,idx,stats,_=cv.connectedComponentsWithStats(np.uint8(other))
    guard=other&((stats[idx,2]>.21*w)|(stats[idx,3]>1.3*max(H,h)))
    mask=grow(seed|((delta>10)&adjacent&~guard),3)&~guard
    if (mask&~stock&~seed).mean()>.145:return
    if any(ts.overlap(rect,q) for q in others):return
    import paper_islands
    fixed=rgb.copy()
    sample=stock&~mask
    if sample.mean()<.14:return
    fixed[mask]=paper_islands.smooth(rgb,sample,max(4,h/10))[mask]
    style=dict(z,ink=press_ink.css(dye),bold=True,align='center',single_line=True,
               box=(l+X,t+Y,l+X+W,t+Y+H),role='title')
    if z.get('local') is not None:mask[:]=True
    return style,(rect,Image.fromarray(fixed),Image.fromarray(np.uint8(mask)*255))

def crayon(pic,z,others,ts):
    """Repair coloured lettering inside a separately drawn coloured outline."""
    if not z.get('auto_margin') or z['vertical'] or abs(z['angle'])>6 or z['outline']:return
    x,y,r,b=z['box']
    w,h=r-x,b-y
    if not (70<=h<=520 and w>1.55*h and w*h<960000 and len(z['source'])>=4):return
    if min(x,y)<0 or r>pic.width or b>pic.height:return
    pad=max(7,min(40,h//5))
    l,t,u,v=rect=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
    rgb=np.asarray(pic.crop(rect))
    paper=(np.ptp(rgb,axis=2)<32)&(rgb.min(2)>126)
    if paper.mean()<.41:return
    base=np.median(rgb[paper],0)
    if min(base)<154 or max(base)>236 or (np.max(abs(rgb-base),axis=2)<20).mean()<.35:return
    tile=rgb[y-t:b-t,x-l:r-l]
    dyed=tile[np.ptp(tile,2)>85]
    if len(dyed)<.044*w*h:return
    color=np.median(dyed,0)
    if z.get('local') is None and ts.color(z['ink']) and max(abs(color-ts.color(z['ink'])))>50:return
    hsv=cv.cvtColor(rgb,cv.COLOR_RGB2HSV)
    hue=int(cv.cvtColor(np.uint8([[color]]),cv.COLOR_RGB2HSV)[0,0,0])
    diff=abs((hsv[:,:,0].astype(int)-hue+90)%180-90)
    coloured=(np.ptp(rgb,2)>61)
    main=(diff<=8)&coloured
    n,ids,st,_=cv.connectedComponentsWithStats(np.uint8(main))
    a,c,d,f,area=st.T
    inside=np.bincount(ids[y-t:b-t,x-l:r-l].flatten(),minlength=n)
    selected=(inside>.68*area)&(d<.42*w)&(f<.97*h)&(area>.00017*w*h)
    selected[0]=False
    if selected.sum()<4:return
    core=selected[ids]
    if core.sum()<.032*w*h or np.ptp(np.where(core)[1])<.67*w:return
    # Trace a different-coloured rim or a very long continuous outline.
    border=coloured&~core&((diff>8)|(d[ids]>.42*w))
    count,bids,parts,_=cv.connectedComponentsWithStats(np.uint8(border))
    separate=(parts[:,2]>.34*w)|(parts[:,3]>.59*h)
    separate[0]=False
    frame=separate[bids]
    if frame.sum()<.004*rgb.shape[0]*rgb.shape[1]:return
    radius=max(3,min(10,round(h*.047)))
    near=np.max(abs(rgb-color),axis=2)<64
    interior=np.zeros_like(core)
    interior[y-t:b-t,x-l:r-l]=True
    fragments=near&interior&~frame&(diff<=12)&(d[ids]<.20*w)&(f[ids]<.4*h)
    if frame.any() and np.median(diff[frame])<13:fragments&=grow(core,radius*2)
    mask=grow(core|fragments,radius)&~grow(frame,2)
    if (mask&~(grow(paper,2)|core)).mean()>.045:return
    # Check that unpainted neighbours around the lettering really agree.
    ring=grow(mask,4)&~mask&~frame
    if not ring.any() or (np.max(abs(rgb[ring]-base),axis=1)<32).mean()<.62:return
    xx,yy,ww,hh=cv.boundingRect(np.uint8(core))
    left,top,right,bottom=l+xx,t+yy,l+xx+ww,t+yy+hh
    for q in others:
        if ts.overlap((left,top,right,bottom),q)>.12*ww*hh:return
    # Grow only into nearby bare paper, never through a coloured rim.
    inner=(left+ww//34,top+hh//25,right-ww//34,bottom-hh//25)
    for step in range(7):
        if frame[inner[1]-t:inner[3]-t,inner[0]-l:inner[2]-l].sum()<.001*ww*hh:break
        inner=(inner[0]+ww//40,inner[1]+hh//41,inner[2]-ww//40,inner[3]-hh//41)
    else:return
    healed=rgb.copy()
    good=np.float32(paper&~mask)
    sigma=max(3,h/21)
    mass=cv.GaussianBlur(good,(0,0),sigma)
    value=cv.GaussianBlur(rgb*good[:,:,None],(0,0),sigma)/np.maximum(mass[:,:,None],.001)
    value[mass<.02]=base
    healed[mask]=np.uint8(np.clip(value[mask],0,255))
    style=dict(z,box=inner,align='center',ink=press_ink.css(tuple(map(int,color))),bold=True,
               single_line='\n' not in z['ko'] and ww>3.4*hh)
    if z.get('local') is not None:
        mask[:]=True
    for i,j,k,e in others:
        if i<u and k>l and j<v and e>t:mask[max(j-t,0):e-t,max(i-l,0):k-l]=False
    return style,(rect,Image.fromarray(healed),Image.fromarray(np.uint8(mask)*255))

def disc_rows(pic,a,fit):
    """Use the position of each disc even when OCR grouped staggered rows."""
    src=a['source'].splitlines()
    ko=a['ko'].splitlines()
    if len(src)==1:return medallions(pic,a,fit)
    if not 2<=len(src)==len(ko)<=8:return
    x,y,r,b=a['box']
    step=(b-y)/len(src)
    if not 32<=step<=240:return
    rows=[]
    for k,(original,text) in enumerate(zip(src,ko)):
        rect=(x,round(y+k*step),r,round(y+(k+1)*step))
        line=dict(a,box=rect,source=original,ko=text)
        row=medallions(pic,line,fit)
        if not row:
            # Tighten to the measured baseline on staggered, uneven rows.
            ys=np.where(np.asarray(pic.crop(rect)).max(2)<96)[0]
            if ys.size:
                mid=rect[1]+int(np.median(ys))
                half=round(step*.46)
                row=medallions(pic,dict(line,box=(x,mid-half,r,mid+half)),fit)
        if not row:return
        rows.append(row)
    left,top=min(q[0][0] for q in rows),min(q[0][1] for q in rows)
    rect=left,top,max(q[0][2] for q in rows),max(q[0][3] for q in rows)
    panel=pic.crop(rect)
    mask=Image.new('L',panel.size)
    labels=[]
    for (l,t,_,_),patch,ink,items in rows:
        pos=l-left,t-top
        panel.paste(patch,pos,ink)
        mask.paste(255,(pos[0],pos[1],pos[0]+ink.width,pos[1]+ink.height),ink)
        labels.extend(items)
    return rect,panel,mask,labels


def medallions(pic,a,fit):
    """Recover individual labels on a row of coloured discs."""
    import re
    x,y,r,b=a['box']
    h,w=b-y,r-x
    text=''.join(a['ko'].split())
    count=len(''.join(a['source'].split()))
    if (not 3<=count<=16 or not 2<=len(text)<=count*(2 if h>=48 else 1.5) or len(text)<count-1
            or not re.fullmatch('[가-힣]+',text) or not 32<=h<=240 or not 1.7*h<w<1500
            or not 0<=x<r<=pic.width or not 0<=y<b<=pic.height
            or abs(a['angle'])>12 or a['vertical'] or a['outline'] or not a.get('auto_margin')):return
    p=max(5,h//5)
    l,t,u,v=rect=max(x-p,0),max(y-p,0),min(r+p,pic.width),min(b+p,pic.height)
    raw=np.asarray(pic.crop(rect))
    saturated=(np.ptp(raw,axis=2)>118)&(raw.max(2)>195)
    if saturated.mean()<.17:return
    dye=np.median(raw[saturated],axis=0)
    low=np.argmin(dye)
    if min(dye)>105 or np.mean(dye)<136:return
    weak=raw[:,:,low]
    if (weak>170).mean()<.21:return
    mask=cv.morphologyEx(np.uint8(weak<152),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    depth=cv.distanceTransform(mask,cv.DIST_L2,5)
    top=cv.dilate(depth,np.ones((round(h*.46),)*2,np.uint8))
    yy,xx=np.where((depth==top)&(top>h*.186))
    centers=[]
    for j,i in sorted(zip(yy,xx),key=lambda k:-depth[k[0],k[1]]):
        if not x<i+l<r or abs(j+t-(y+b)/2)>.27*h:continue
        radius=round(float(depth[j,i]))
        if radius>.62*h or any(abs(i-cx)<radius for cx,cy,z in centers):continue
        centers.append((int(i),int(j),radius))
    if len(centers)!=count:return
    centers.sort()
    for (a1,_,d),(a2,_,e) in zip(centers,centers[1:]):
        if not .78*(d+e)<a2-a1<1.28*(d+e):return
    # Use two syllables in a wide cell if the target grew. For a shorter
    # word distribute it symmetrically over the full row.
    allocation=np.ones(count,int)
    for k in np.argsort([-z for _,_,z in centers])[:max(0,len(text)-count)]:allocation[k]+=1
    out=raw.copy()
    changed=np.zeros(raw.shape[:2],np.uint8)
    offset=0
    slots=[]
    for (i,j,d),amount in zip(centers,allocation):
        circle=np.zeros_like(mask)
        cv.circle(circle,(i,j),d+2,1,-1)
        inset=(circle>0)&(weak<155)
        black=inset&(raw.max(2)<119)
        pigment=inset&saturated
        if black.sum()<.17*d*d or pigment.sum()<1.05*d*d:return
        tone=np.median(raw[pigment],axis=0)
        if abs(tone-dye).max()>50:return
        # Restrict repair to the dark strokes and their compression halo.
        inside=cv.erode(np.uint8(inset),np.ones((5,5),np.uint8))>0
        erase=(inset&grow(inset&(raw.max(2)<178),2))|(inside&grow(black,4))
        out[erase]=tone
        changed[erase]=255
        if len(text)>=count:
            rad=int(d*(.84 if amount>1 else .70))
            slot=(l+i-rad,t+j-rad,l+i+rad,t+j+rad)
            if min(slot[:2])<0 or slot[2]>pic.width or slot[3]>pic.height:return
            slots.append((slot,text[offset:offset+amount]))
            offset+=amount
    if not slots:
        # Leave the spare disc as an intentional spacer. Interpolation
        # can push strokes into the gap and off the coloured background.
        for k,ch in enumerate(text):
            i,j,d=centers[round(k*(count-1)/(len(text)-1))]
            rad=round(.70*d)
            slots.append(((l+i-rad,t+j-rad,l+i+rad,t+j+rad),ch))
    labels=[]
    for box,s in slots:
        style=dict(a,box=box,ko=s,ink='#19171A',role='title',align='center',bold=True,angle=0,
                   single_line=True,dense=True)
        try:fit(style,box[2]-box[0],box[3]-box[1])
        except (ValueError,OSError,cv.error):return
        labels.append(style)
    return rect,Image.fromarray(out),Image.fromarray(changed),labels
