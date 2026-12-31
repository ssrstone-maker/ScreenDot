"""Fit horizontal Korean inside the actual white interior of a speech balloon."""
import re
import cv2 as cv
import numpy as np
import letter_pass
from PIL import Image
from collections import namedtuple

Patch=namedtuple('Patch','members rect mask tile')

def independent(rows,indices):
    if len(indices)<2:return False
    active=[rows[i] for i in indices]
    # A single merged style loses the other speaker, original ink or emphasis.
    return (len({a.get('speech',0) for a in active})>1
            or any(a.get('emphasis') for a in active)
            or len({a.get('ink','').lower() for a in active})>1
            or len({a.get('role') for a in active})>1)


def inside_rect(paper,focus):
    # Candidate centre lines form rectangles entirely inside a contour.
    safe=cv.erode(paper,np.ones((3,3),np.uint8),borderValue=0)
    h,w=safe.shape
    fx,fy=focus
    best=None
    for cx in {fx,w//2,(fx+w//2)//2}:
        if not 0<=cx<w:continue
        left=cx-np.argmax((safe[:,cx::-1]==0),axis=1)+1
        left[safe[:,0:cx+1].all(1)]=0
        right=cx+np.argmax(safe[:,cx:]==0,axis=1)
        right[safe[:,cx:].all(1)]=w
        for top in range(0,h-7,max(1,h//32)):
            ls=np.maximum.accumulate(left[top:])
            rs=np.minimum.accumulate(right[top:])
            heights=np.arange(1,h-top+1)
            score=(rs-ls)*heights
            score[(heights<8)|(rs-ls<9)]=0
            score=score/(1+abs((ls+rs)/2-fx)/w+abs(top+heights/2-fy)/h)
            idx=int(np.argmax(score))
            if score[idx]>0 and (not best or score[idx]>best[0]):
                best=score[idx],(int(ls[idx]),top,int(rs[idx]),top+idx+1)
    return best and best[1]

def sign_columns(crop,ink,paper,entry,render):
    """Use the measured ink gutter to keep both columns of an enclosed sign."""
    if (entry.get('local') is None or not entry.get('auto_margin') or
            entry.get('role') not in ('title','text') or entry.get('angle') or
            len(entry.get('source','').strip())<4):return
    h,w=ink.shape
    words=entry['ko'].split()
    if not (1.28*w<h<3*w and w>=58 and paper.mean()>.80 and len(words)==2):return
    mid=np.arange(int(.37*w),int(.66*w))
    empty=mid[ink[:,mid].sum(0)==0]
    if len(empty)<2:return
    split=int(np.median(empty))
    if ink[:,split].any():return
    tile=Image.fromarray(crop.copy())
    bg=tuple(map(int,np.median(crop[(paper>0)&(ink==0)],axis=0)))
    mask=cv.dilate(ink,np.ones((3,3),np.uint8))&paper
    tile.paste(bg,(0,0,w,h),Image.fromarray(mask*255))
    for text,start,end in ((words[0],split,w),(words[1],0,split)):
        x,y,cw,ch=cv.boundingRect(ink[:,start:end])
        if not (2<=len(text)<=10 and .24*w<cw<.59*w and ch>.65*h and ch>cw*1.9):return
        area=paper[y:y+ch,x+start:x+start+cw]
        if area.mean()<.93:return
        entry2=dict(entry,ko=text,role='title',align='center',vertical=True,
                    one_column=True,paper=True,outline='',bold=False)
        try:layer=render(entry2,cw,ch)
        except (ValueError,OSError,cv.error):return
        if layer.height<.6*ch or layer.width>cw or layer.height>ch:return
        letter_pass.place(render,tile,layer,(start+x+(cw-layer.width)//2,y+(ch-layer.height)//2))
    return tile


def separate_stacked(crop,paper,ink,display,regions,x,y,render):
    """Two balloons can share white pixels at a small break in a panel divider."""
    if len(display)<2:return
    ordered=sorted(display,key=lambda i:regions[i]['box'][1])
    h,w=paper.shape
    gaps=[]
    for k in range(1,len(ordered)):
        end=max(regions[i]['box'][3] for i in ordered[:k])-y
        start=regions[ordered[k]]['box'][1]-y
        if not 0<end<start-3<h or start-end<.032*h:continue
        if not .19*h<end<.82*h:continue
        line=(crop[end:start].max(2)<145)
        run=cv.morphologyEx(np.uint8(line),cv.MORPH_OPEN,
                            np.ones((1,max(6,int(w*.18))),np.uint8))
        if not run.any():continue
        border=end+int(run.sum(1).argmax())
        gaps.append((k,border))
    if not gaps:return
    tile=Image.fromarray(crop.copy())
    core=cv.dilate(ink,np.ones((3,3),np.uint8))&paper
    field=(paper>0)&(crop.min(2)>197)
    if not field.any():return
    for k,border in gaps:core[max(0,border-2):border+3]=0
    bg=tuple(map(int,np.median(crop[field],axis=0)))
    tile.paste(bg,(0,0,w,h),Image.fromarray(core*255))
    first=top=0
    for stop,bottom in gaps+[(len(ordered),h)]:
        parts=ordered[first:stop]
        boxes=[regions[i]['box'] for i in parts]
        fx=(min(q[0] for q in boxes)+max(q[2] for q in boxes))//2-x
        fy=(min(q[1] for q in boxes)+max(q[3] for q in boxes))//2-y-top
        piece=paper[top:bottom].copy()
        piece[:2]=0
        piece[-2:]=0
        q=inside_rect(piece,(fx,fy))
        if not q:return
        l,t,r,b=q
        if independent(regions,parts):return
        if len(parts)>1:
            standing=sum(v-z>u-c for c,z,u,v in boxes)>len(boxes)*.5
            if standing:parts.sort(key=lambda i:-regions[i]['box'][2])
        text=' '.join(regions[i]['ko'].strip() for i in parts)
        style=dict(regions[parts[0]],ko=text,align='center',vertical=False,angle=0,outline='',paper=True)
        try:layer=render(style,r-l,b-t)
        except (ValueError,OSError,cv.error):return
        if layer.width>r-l or layer.height>b-t:return
        letter_pass.place(render,tile,layer,((l+r-layer.width)//2,top+(t+b-layer.height)//2))
        first,top=stop,bottom
    return tile

def inset_copy(rgb,regions,protect,render):
    """A coloured balloon or a pale, tightly packed paragraph with a rim.

    Trace the paper connected to the text. A hand or an illustration can
    interrupt the rim, so use an interior rectangle for the replacement
    and leave the exterior (including any intrusions) alone.
    """
    taken=set()
    for i,a in enumerate(regions):
        if i in taken or not a.get('auto_margin') or abs(a.get('angle',0))>15:continue
        effect=a.get('role')=='effect' and a.get('vertical')
        if a.get('vertical') and not effect:continue
        if not re.fullmatch('#[0-9a-fA-F]{6}',a['ink']):continue
        colour=bytes.fromhex(a['ink'][1:])
        dense=(a.get('role')=='text' and len(a['source'])>=55 and a['source'].count('\n')>=4)
        dialogue=a.get('role')=='dialogue'
        if not (dense or dialogue or effect) or not re.search('[가-힣]',a['ko']):continue
        l,t,r,b=a['box']
        if min(r-l,b-t)<32 or (r-l)*(b-t)>480000:continue
        pad=max(22,min(240,max(r-l,b-t)//2)) if dense else max(175,min(550,round(1.4*max(r-l,b-t))))
        left,top=max(0,l-pad),max(0,t-pad)
        crop=rgb[top:b+pad,left:r+pad]
        center=np.s_[t-top:b-top,l-left:r-left]
        tone=np.median(crop[center].reshape(-1,3),0)
        if np.median(tone)<180 or max(abs(tone-list(colour)))<100:continue
        field=cv.inRange(crop,np.maximum(0,tone-28),np.minimum(255,tone+28))
        if dense:field[np.ptp(crop,axis=2)>11]=0
        _,labels,stats,_=cv.connectedComponentsWithStats(field)
        if len(stats)<2:continue
        j=int(np.argmax(np.bincount(labels[center].flatten(),minlength=len(stats))[1:]))+1
        x,y,w,h,count=map(int,stats[j])
        if x==0 or y==0 or x+w==crop.shape[1] or y+h==crop.shape[0]:continue
        ratio=w*h/((r-l)*(b-t))
        if not .40*w*h<count or not .84<ratio<(2.65 if dense else 8):continue
        field=np.uint8(labels[y:y+h,x:x+w]==j)
        paper=cv.drawContours(np.zeros_like(field),cv.findContours(field,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,1,-1)
        x+=left;y+=top
        if paper.mean()<.51 or count<.52*paper.sum():continue
        def share(box):
            u,v,s,d=box
            if u>=x+w or s<=x or v>=y+h or d<=y:return 0
            return paper[max(0,v-y):d-y,max(0,u-x):s-x].sum()/((s-u)*(d-v))
        if share(a['box'])<(.79 if dense else .50) or any(share(q)>0 for q in protect):continue
        if effect:
            # A diagonal change of paper tone may run through the letters.
            # A single connected field is then only half of the inscription.
            strokes=np.max(abs(crop[center].astype(float)-list(colour)),axis=2)<80
            inside=np.zeros(strokes.shape,bool)
            xx,yy,uu,vv=max(x,l),max(y,t),min(x+w,r),min(y+h,b)
            inside[yy-t:vv-t,xx-l:uu-l]=paper[yy-y:vv-y,xx-x:uu-x]
            if (strokes&~inside).sum()>.06*strokes.sum():
                continue
        hits=[k for k,z in enumerate(regions) if share(z['box'])>.10]
        # An outlined effect may protrude into the balloon from outside.
        # Exclude that island from both restoration and the usable interior.
        if dialogue:
            for k in hits.copy():
                z=regions[k]
                if k==i or z.get('role')!='effect' or not z.get('outline') or (share(z['box'])>.84 and (not z.get('reidentified') or not z.get('vertical'))):continue
                l0,t0,r0,b0=z['box']
                paper[max(0,t0-y-3):b0-y+3,max(0,l0-x-3):r0-x+3]=0
                hits.remove(k)
        if not dense and hits!=[i]:continue
        if any(k in taken or (k!=i and share(regions[k]['box'])<.80) or
               (k!=i and (regions[k].get('role') not in ('caption','text') or
                          regions[k].get('angle') or regions[k].get('vertical') or
                          regions[k]['ink']!=a['ink'] or not re.search('[가-힣]',regions[k]['ko'])))
               for k in hits):continue
        tile=rgb[y:y+h,x:x+w]
        holes=paper & (1-field)
        _,_,parts,_=cv.connectedComponentsWithStats(holes)
        if len(parts)<5 or np.max(parts[1:,4])>.09*paper.sum():continue
        runs=[]
        if dialogue or effect:
            from speech_runs import pigments
            # A partly detected column may only cover a fraction of the ink.
            # Require a closed field with ink matching the actual text.
            marks=tile[holes>0]
            fills=[tuple(colour)]+[tuple(bytes.fromhex(c[1:])) for _,c in a.get('emphasis',[])]
            known=np.zeros(len(marks),bool)
            for fill in fills:
                known |= np.max(abs(marks.astype(float)-fill),axis=1)<85
            if known.mean()<.15:continue
            if effect:
                if (marks.max(1)<110).mean()<.62 or min(tone)>180 or len(parts)>22:continue
            else:
                # Colored artwork outside a sloping monochrome dialogue box
                # must not count as an emphasis word.
                if abs(a['angle'])>=7:
                    _,labels2,stats2,_=cv.connectedComponentsWithStats(holes)
                    for j2,(xx,yy,ww,hh,nn) in enumerate(stats2[1:].tolist(),1):
                        if nn<60 or x+xx+ww>=l and x+xx<=r and y+yy+hh>=t and y+yy<=b:continue
                        part=labels2==j2
                        if (np.ptp(tile[part],axis=1)>95).mean()>.6:
                            paper[part]=holes[part]=0
                runs=pigments(tile,holes,tone,a['angle'],bool(re.search('[ぁ-ヿ一-鿿]',a['source'])))
                if not runs and (np.ptp(marks,axis=1)>90).mean()<.16:
                    if abs(a['angle'])<7 or (marks.max(1)<120).mean()<.64:continue
            if ratio>2.65 and not (effect or runs):continue
        rect=inside_rect(paper,(w//2,h//2))
        if not rect:continue
        u,v,s,d=rect
        if (s-u)*(d-v)<(.32 if runs else .44)*paper.sum():continue
        if independent(regions,hits):continue
        hits.sort(key=lambda k:regions[k]['box'][1])
        text='\n'.join(' '.join(regions[k]['ko'].split()) for k in hits)
        style=dict(a,ko=text,align='center',angle=0,outline='',vertical=False,role='dialogue',paper=True)
        if runs:style['ink_runs']=runs
        try:layer=render(style,s-u,d-v)
        except (ValueError,OSError,cv.error):continue
        if layer.width>s-u or layer.height>d-v:continue
        result=Image.fromarray(tile.copy())
        mask=cv.dilate(holes,np.ones((3,3),np.uint8))&paper
        bg=tuple(map(int,np.median(tile[field>0],0)))
        result.paste(bg,(0,0,w,h),Image.fromarray(mask*255))
        letter_pass.place(render,result,layer,((s+u-layer.width)//2,(v+d-layer.height)//2))
        taken.update(hits)
        yield Patch(hits,(x,y,x+w,y+h),Image.fromarray(paper*255),result)

def utterances(pic,rows,protect,render):
    """Typeset consecutive columns inside a single uniform speech field."""
    from source_map import union,common
    from speech_runs import phrase_colors
    groups={}
    for i,a in enumerate(rows):
        if (a.get('speech') and a.get('auto_margin') and a.get('role')=='dialogue'
                and a.get('surface')=='plain' and a.get('flow')=='columns'
                and not a.get('guards') and not a.get('outline') and abs(a.get('angle',0))<=22):
            groups.setdefault(a['speech'],[]).append(i)
    for ids in groups.values():
        if len(ids)<2:continue
        parts=[rows[i] for i in ids]
        if any(not re.search('[가-힣]',a['ko']) or not re.fullmatch('#[0-9a-fA-F]{6}',a['ink']) for a in parts):continue
        boxes=[a['box'] for a in parts]
        # One colour change may split a single column into two shorter boxes.
        if not any(all(t<q[3] and b>q[1] for q in boxes) for _,t,_,b in boxes):continue
        left,top,right,bottom=union(boxes)
        if (right-left)*(bottom-top)>1350000 or min(right-left,bottom-top)<30:continue
        pad=min(18,max(4,(right-left)//20))
        # A tilted source column has a wider projection than its OCR strip.
        # Keep the same mask and contour checks on the wider search field.
        if any(abs(a.get('angle',0))>6 for a in parts):
            pad=max(pad,min(64,round((bottom-top)*.12)))
        x,y,r,b=rect=(max(0,left-pad),max(0,top-pad),min(pic.width,right+pad),min(pic.height,bottom+pad))
        nearby=[z['box'] for j,z in enumerate(rows) if j not in ids and common(rect,z['box'])]
        if any(common(rect,q) for q in protect):continue
        if any(common(rect,q)>.14*(r-x)*(b-y) for q in nearby):continue
        raw=np.asarray(pic.crop(rect))
        h,w=raw.shape[:2]
        tone=np.median(raw,axis=(0,1))
        field=np.abs(raw.astype(np.int16)-tone).max(2)<20
        if field.mean()<.54 or np.median(tone)<172:continue
        # Per-region ink limits prevent picking up unrelated art in the bounding union.
        seed=np.zeros_like(field)
        requested=np.zeros_like(field)
        colors=[]
        for a in parts:
            l,t,u,v=a['box']
            win=np.s_[max(0,t-y-pad):v-y+pad,max(0,l-x-pad):u-x+pad]
            requested[t-y:v-y,l-x:u-x]=True
            base=tuple(bytes.fromhex(a['ink'][1:]))
            colors.extend(phrase_colors(a['ko'],base,a.get('emphasis'),None,a.get('occurrences'))
                          or [base]*len(''.join(a['ko'].split())))
            for c in [a['ink']]+[p[1] for p in a.get('emphasis',[])]:
                ink=tuple(bytes.fromhex(c[1:]))
                if np.max(np.abs(tone-ink))>72:
                    seed[win]|=np.abs(raw[win].astype(np.int16)-ink).max(2)<58
        blocked=np.zeros_like(field)
        for l,t,u,v in nearby:
            blocked[max(0,t-y-2):v-y+2,max(0,l-x-2):u-x+2]=True
        seed&=~blocked
        count,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(~field))
        l,t,u,v,n=stats.T
        ok=(l>0)&(t>0)&(l+u<w)&(t+v<h)&(u<w*.58)&(v<h*.55)
        ok&=np.bincount(labels[seed],minlength=count)>0
        ok[0]=False
        old=ok[labels]
        # Exterior ink on the expanded margin can be a panel border or art.
        # Never erase edge-connected shapes. Assess coverage only at the text.
        verify=seed&requested if any(a.get('angle') for a in parts) else seed
        if old.mean()<.015 or not verify.any() or (verify&~old).sum()>.09*verify.sum():continue
        old&=~blocked
        paper=np.uint8((old|field)&~blocked)
        safe=inside_rect(paper,(w//2,h//2))
        if not safe:continue
        l,t,u,v=safe
        if (u-l)*(v-t)<.32*w*h:continue
        style=dict(parts[0],ko=' '.join(a['ko'] for a in parts),align='center',vertical=False,
                   paper=True,angle=0,span_colors=colors,emphasis=[],ink_runs=[],_size_limit=None)
        try:layer=render(style,u-l-4,v-t-4)
        except (ValueError,OSError,cv.error):continue
        tile=Image.fromarray(raw.copy())
        tile.paste(tuple(map(int,tone)),(0,0,w,h),Image.fromarray(np.uint8(old)*255))
        letter_pass.place(render,tile,layer,((l+u-layer.width)//2,(t+v-layer.height)//2))
        yield Patch(ids,rect,Image.fromarray(paper*255),tile)


def enclosed_labels(pic,rows,protect,claimed,render):
    """Read the slope and enclosed ink of a narrow sign, even if OCR reported zero tilt."""
    from source_map import common
    for index,a in enumerate(rows):
        if (index in claimed or not a.get('vertical') or not a.get('auto_margin')
                or a.get('role') not in ('caption','text') or a.get('surface')!='plain'
                or a.get('outline') or a.get('fx') or a.get('emphasis')
                or not re.fullmatch('#[0-9a-fA-F]{6}',a['ink']) or max(bytes.fromhex(a['ink'][1:]))>95):continue
        l,t,r,b=a['box']
        w,h=r-l,b-t
        if not 18<w<245 or not 1.6*w<h<6*w or len(a['source'])<3:continue
        pad=max(12,min(48,round(.45*w)))
        q=max(0,l-pad),max(0,t-pad),min(pic.width,r+pad),min(pic.height,b+pad)
        if any(common(q,z) for z in protect) or any(common(q,z['box']) for z in rows if z is not a):continue
        raw=np.asarray(pic.crop(q))
        white=raw.min(2)>218
        n,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(white))
        ix=1+np.argmax(stats[1:,4]) if n>1 else 0
        if not ix:continue
        x,y,u,v,p=stats[ix]
        if x<1 or y<1 or x+u>=raw.shape[1] or y+v>=raw.shape[0] or p<.27*w*h:continue
        panel=labels==ix
        yy,xx=np.nonzero(panel)
        (cx,cy),(width,height),angle=cv.minAreaRect(np.int32(np.c_[xx,yy]))
        if width>height:width,height,angle=height,width,angle-90
        if not 4<abs(angle)<38 or height<2*width or not .73*h<height<1.65*h or p<.51*width*height:continue
        # Ink holes are disconnected from the exterior, including fingers
        # crossing the border. Fit the glyph layer before making any edits.
        n,ids,_,_=cv.connectedComponentsWithStats(np.uint8(~panel))
        holes=(ids!=ids[0,0])&~panel
        black=holes&(raw.max(2)<115)
        if black.sum()<.035*p or holes.sum()>.4*p or (np.ptp(raw[holes],axis=1)>34).mean()>.04:continue
        safe=panel|holes
        tile=Image.fromarray(raw.copy())
        style=dict(a,angle=0,one_column=True,align='center')
        for factor in (.91,.83,.75):
            try:layer=render(style,int(width*.74),int(height*factor))
            except (OSError,ValueError,cv.error):continue
            layer=layer.rotate(-angle,resample=Image.Resampling.BICUBIC,expand=True)
            left,top=round(cx-layer.width/2),round(cy-layer.height/2)
            if left<0 or top<0 or left+layer.width>tile.width or top+layer.height>tile.height:continue
            valid=safe[top:top+layer.height,left:left+layer.width]
            if ((np.asarray(layer)[:,:,3]>12)&~valid).any():continue
            wipe=(cv.dilate(np.uint8(holes),np.ones((3,3),np.uint8))>0)&safe
            tile.paste(tuple(map(int,np.median(raw[panel],axis=0))),(0,0,*tile.size),Image.fromarray(np.uint8(wipe)*255))
            letter_pass.place(render,tile,layer,(left,top))
            yield Patch([index],q,Image.fromarray(np.uint8(safe)*255),tile)
            break

def plan(pic,regions,protect,render):
    if not regions or pic.width*pic.height>18000000:return []
    groups=list(utterances(pic,regions,protect,render))
    groups.extend(enclosed_labels(pic,regions,protect,{i for p in groups for i in p.members},render))
    claimed={i for p in groups for i in p.members}
    protect=list(protect)+[p.rect for p in groups]
    candidates=[]
    for i,a in enumerate(regions):
        if i in claimed:continue
        x,y,r,b=a['box']
        if (not 0<=x<r<=pic.width or not 0<=y<b<=pic.height or
            not re.search('[가-힣]',a['ko']) or a.get('role') in ('effect','logo','title')
            or abs(a.get('angle',0))>(50 if a.get('role')=='dialogue' and max(r-x,b-y)<=120 else
                22 if a.get('role')=='dialogue' and a.get('flow')=='columns' and a.get('speech') else 7)
            or (a.get('vertical') and not (a.get('auto_margin') and r-x<=56 and b-y<=160
                    and b-y>=1.6*(r-x) and len(a['source'])<=8))):continue
        candidates.append((i,x,y,r,b))
    if not candidates:return groups+list(inset_copy(np.asarray(pic),regions,protect,render))
    rgb=np.asarray(pic)
    light=cv.inRange(rgb,(216,216,216),(255,255,255))
    # Include pale tinted paper only when its interior is a uniform field
    # near an actual line. Skin, complex illustrations and gradients must
    # not connect two independent balloons across a border.
    for i,l,t,r,b in candidates:
        if b-t<1.45*(r-l) or b-t>290 or r-l>100:continue
        area=rgb[t:b,l:r]
        tone=np.median(area.reshape(-1,3),0)
        if min(tone)<168 or min(tone)>=216 or max(tone)<233:continue
        if (np.max(abs(area-tone),2)<18).mean()<.46:continue
        band=max(r-l,b-t)
        xa,ya=max(0,l-band),max(0,t-band)
        sl=np.s_[ya:b+band,xa:r+band]
        tint=cv.inRange(rgb[sl],np.maximum(tone-24,0),np.minimum(tone+24,255))
        if (tint>0).mean()>.46:continue
        # Adjacent tinted scenery has no closed rim. Only add the
        # component behind this run when it has its own dark enclosure.
        n,labels,stats,_=cv.connectedComponentsWithStats(tint)
        inside=labels[t-ya:b-ya,l-xa:r-xa]
        j=int(np.bincount(inside.flatten(),minlength=n)[1:].argmax()+1) if n>1 else 0
        if not j:continue
        bx,by,bw,bh,_=stats[j]
        if l<xa+bx-2 or r>xa+bx+bw+2 or t<ya+by-2 or b>ya+by+bh+2:continue
        target=np.uint8(labels==j)
        if stats[j,4]>8*(b-t)*(r-l):continue
        outlines=cv.findContours(target,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        solid=cv.drawContours(np.zeros_like(target),outlines,-1,1,-1)
        rim=cv.dilate(solid,np.ones((3,3),np.uint8))>solid
        if not rim.any() or (rgb[sl][rim].max(1)<184).mean()<.54:continue
        light[sl]|=target*255
    _,ids,stats,_=cv.connectedComponentsWithStats(light)
    patches=groups+list(inset_copy(rgb,regions,protect,render))
    taken={i for patch in patches for i in patch.members}
    for j,(x,y,w,h,count) in enumerate(stats[1:].tolist(),1):
        if min(w,h)<20 or count<.32*w*h or w*h>min(1100000,.49*ids.size):continue
        nearby=[(i,l,t,r,b) for i,l,t,r,b in candidates if i not in taken and
                l<x+w and t<y+h and r>x and b>y]
        if not nearby:continue
        large=w*h>.28*ids.size
        long_dialogue=False
        if large and len(nearby)==1:
            i,l,t,r,b=nearby[0]
            long_dialogue=(regions[i].get('local') is not None and len(regions[i]['source'])>=14
                           and 0<x and 0<y and x+w<pic.width and y+h<pic.height
                           and .72*w*h<=(r-l)*(b-t)<=1.04*w*h and .66<w/h<1.45)
            if long_dialogue:large=False
        if large and (len(nearby)!=2 or any(regions[i].get('role')!='dialogue'
                                             for i,*_ in nearby)):continue
        field=(ids[y:y+h,x:x+w]==j).astype('uint8')
        contours=cv.findContours(field,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        paper=cv.drawContours(np.zeros_like(field),contours,-1,1,-1)
        if long_dialogue:
            if not .63<paper.mean()<.94:continue
            outer=np.pad(paper,1)
            border=cv.dilate(outer,np.ones((3,3),np.uint8))>outer
            if (rgb[y-1:y+h+1,x-1:x+w+1][border].max(1)<162).mean()<.46:continue
        if paper.mean()<.35 or field.sum()<.55*paper.sum():continue
        crop=rgb[y:y+h,x:x+w]
        original_paper=paper.copy()
        restore=None
        ink=paper*(crop.max(2)<158)
        u,v,iw,ih=cv.boundingRect(ink)
        if min(iw,ih)<7 or not .045<ink.sum()/(iw*ih)<.56:continue
        hits=[];covered=np.zeros_like(ink)
        for i,l,t,r,b in nearby:
            cut=np.s_[max(t-y,0):min(b-y,h),max(l-x,0):min(r-x,w)]
            n=int(ink[cut].sum())
            # A short column can be reported half a character to the side.
            # Only expand within a single enclosed, monochrome interior.
            if (len(nearby)==1 and regions[i].get('auto_margin') and len(regions[i]['source'])<=8
                    and x>0 and y>0 and x+w<pic.width and y+h<pic.height
                    and .63<paper.mean() and w<=4.3*(r-l) and h<=2*(b-t)
                    and .52*(r-l)<=iw<=1.55*(r-l) and .60*(b-t)<=ih<=1.35*(b-t)
                    and ih>1.6*iw and n>.30*ink.sum() and min(w,h)>=24
                    and abs(2*(x+u)+iw-l-r)<1.2*iw and abs(2*(y+v)+ih-t-b)<.42*ih
                    and np.percentile(np.ptp(crop[paper>0],axis=1),97)<44):
                hits.append(i)
                covered[v:v+ih,u:u+iw]=1
                continue
            if n<6 or n<.009*(r-l)*(b-t) or paper[cut].sum()<.40*(r-l)*(b-t):continue
            compact=(len(nearby)==1 and .79<w/h<1.24 and 38<=w<=132 and .47<paper.mean()<.79
                     and w*h<.036*ids.size and iw>.46*w and ih>.46*h and n>.045*w*h
                     and len(regions[i]['source'])<=6 and (crop[paper>0].min(1)>220).mean()>.64)
            if n<(.21 if compact else .32)*cv.countNonZero(cv.inRange(rgb[t:b,l:r],(0,0,0),(158,158,158))):continue
            hits.append(i);covered[cut]=1
        if not hits or (ink*covered).sum()<.73*ink.sum():continue
        # Another region inside this contour (e.g. a sound effect,
        # credit or a different ink colour) still owns its pixels.
        if any(i not in hits and l<x+w and t<y+h and r>x and b>y and
               paper[max(0,t-y):b-y,max(0,l-x):r-x].sum()>.12*(r-l)*(b-t)
               for i,a in enumerate(regions) for l,t,r,b in [a['box']]):continue
        # Short local speech frequently fits a square. Confirm the
        # surrounding curved balloon before treating it as dialogue.
        rounded=(len(hits)==1 and regions[hits[0]].get('local') is not None
                 and .68<w/h<1.45 and .54<paper.mean()<.87 and w*h<.05*ids.size
                 and iw>.28*w and ih>.27*h and len(regions[hits[0]]['source'])<=10)
        if not rounded and not long_dialogue and not any(regions[i].get('role')=='dialogue' or
                   regions[i]['box'][3]-regions[i]['box'][1]>1.15*(regions[i]['box'][2]-regions[i]['box'][0]) for i in hits):continue
        if any(l<x+w and t<y+h and r>x and b>y and
               paper[max(0,t-y):b-y,max(0,l-x):r-x].any() for l,t,r,b in protect):continue
        # A stroke touching the rim is connected to the outside, so a
        # simple hole fill misses the whole character. Bridge narrow notches
        # only within the detected lines, preserving the boundary itself.
        radius=max(3,min(30,round(min(w,h)*.14)))
        kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
        padded=cv.copyMakeBorder(paper,radius,radius,radius,radius,cv.BORDER_CONSTANT,value=0)
        closed=cv.morphologyEx(padded,cv.MORPH_CLOSE,kernel)[radius:-radius,radius:-radius]
        # Keep illustrations protruding into the contour. Coloured islands
        # and their adjacent outlines cannot be part of monochrome text.
        colour=cv.dilate((np.ptp(crop,axis=2)>46).astype('uint8'),np.ones((5,5),np.uint8))
        paper|=closed&cv.dilate(covered,np.ones((5,5),np.uint8))&(1-colour)
        if long_dialogue:paper=original_paper.copy()
        # A folded or pointed edge may be inside the morphological closing.
        # Do not treat the line connected to the exterior as an interior glyph.
        # Only near a neighbouring, separate run of type. Inside a lone
        # balloon kana may legitimately touch the enclosing line.
        adjacent=[z['box'] for i,z in enumerate(regions) if i not in hits
                  for l,t,r,b in [z['box']] if l<x+w+4 and r>x-4 and t<y+h+4 and b>y-4
                  and (r<x+w*.22 or l>x+w*.78 or b<y+h*.22 or t>y+h*.78)]
        if (adjacent or len(hits)>1) and (paper>original_paper).any():
            _,contours,parts,_=cv.connectedComponentsWithStats(np.uint8(crop.max(2)<176))
            outside=np.bincount(contours[original_paper==0],minlength=len(parts))
            border=(outside>.85*parts[:,4])&((parts[:,2]>.24*w)|(parts[:,3]>.24*h))
            border[0]=False
            repair=cv.dilate(np.uint8(border[contours]),np.ones((3,3),np.uint8))
            rim=np.zeros_like(paper)
            if len(hits)>1:
                # A loose OCR union sometimes extends beyond the last
                # printed glyph to the outline of the balloon's tail.
                rim[min(h,v+ih+max(5,ih//10)):]=1
            for l,t,r,b in adjacent:
                rim[max(0,t-y-7):max(0,b-y+7),max(0,l-x-7):max(0,r-x+7)]=1
            paper&=original_paper|(1-repair*rim)
        ink=paper*(crop.max(2)<190)
        rect=inside_rect(paper,(u+iw//2,v+ih//2))
        if not rect:continue
        l,t,r,b=rect
        if (r-l)*(b-t)<.46*iw*ih:
            # A balloon with a break in its outline can connect to the
            # page behind it. Confine both the eraser and text to the
            # actual contiguous column bank, excluding the outside art.
            if len(hits)<3 or not all(regions[i].get('local') is not None for i in hits):continue
            xs=[regions[i]['box'] for i in hits]
            cw=np.median([z-a for a,c,z,d in xs])
            if (max(c for a,c,z,d in xs)-min(c for a,c,z,d in xs)>.5*cw
                    or not all(d-c>1.5*(z-a) for a,c,z,d in xs)):continue
            extent=cv.dilate(covered,np.ones((3,3),np.uint8))
            # Restore notches only along the shared starting edge where
            # several columns touch the same horizontal panel border.
            cap=min(h,max(0,max(c for _,c,_,_ in xs)-y)+round(1.17*cw))
            paper[cap:]=original_paper[cap:]
            ink=extent&paper*(crop.max(2)<190)
            # Ink connected to the outside of an open balloon is often
            # a cheek, a tail or a panel line. Do not erase it.
            _,component,parts,_=cv.connectedComponentsWithStats(np.uint8(crop.max(2)<161))
            inside=np.bincount(component[ink>0],minlength=len(parts))
            replace=inside>=.82*parts[:,4]
            replace[0]=False
            ink[cap:]&=cv.dilate(np.uint8(replace[component]),np.ones((3,3),np.uint8))[cap:]
            if ink.sum()<.75*(covered*(crop.max(2)<158)).sum():continue
            u,v,iw,ih=cv.boundingRect(ink)
            inner=paper.copy()
            inner[:,:max(0,u-5)]=0
            inner[:,u+iw+5:]=0
            rect=inside_rect(inner,(u+iw//2,v+ih//2))
            if not rect:continue
            l,t,r,b=rect
            if (r-l)*(b-t)<.46*iw*ih:continue
            # Keep the safe rectangle in the delivery mask even where
            # a short source column ends above the translated last line.
            extent[t:b,l:r]=1
            paper&=cv.dilate(extent,np.ones((3,3),np.uint8))
            restore=cv.dilate(extent,np.ones((11,11),np.uint8))
            for idx,z in enumerate(regions):
                if idx in hits:continue
                left,top,right,bottom=z['box']
                if left<x+w and top<y+h and right>x and bottom>y:
                    restore[max(0,top-y):bottom-y,max(0,left-x):right-x]=0
            for left,top,right,bottom in protect:
                if left<x+w and top<y+h and right>x and bottom>y:
                    restore[max(0,top-y):bottom-y,max(0,left-x):right-x]=0
        if len(hits)>1:
            vertical=sum(regions[i]['box'][3]-regions[i]['box'][1]>
                         regions[i]['box'][2]-regions[i]['box'][0] for i in hits)>len(hits)/2
            def order(i):
                a,c,e,f=regions[i]['box']
                return (-e,c) if vertical else (c,a)
            hits.sort(key=order)
        a=regions[hits[0]]
        if any(not re.fullmatch('#[0-9A-Fa-f]{6}',regions[i]['ink']) or
               max(bytes.fromhex(regions[i]['ink'][1:]))>140 for i in hits):continue
        display=[]
        for i in hits:
            cur=regions[i]
            if display:
                prev=regions[display[-1]]
                a0,b0,a1,b1=prev['box'];c0,d0,c1,d1=cur['box']
                # A balloon transcription may be attached to both of its
                # overlapping, individually too-short Japanese columns.
                if (cur.get('local') is not None and len(cur['source'])>=4
                    and cur['source']==prev['source'] and cur['ko']==prev['ko']
                    and min(a1,c1)>max(a0,c0) and min(b1,d1)>max(b0,d0)
                    and min(b1-b0,d1-d0)>1.6*max(a1-a0,c1-c0)
                    and len(cur['source'])*min(a1-a0,c1-c0)>max(b1-b0,d1-d0)*1.26):continue
            display.append(i)
        stacked=separate_stacked(crop,paper,ink,display,regions,x,y,render)
        if stacked is not None:
            patches.append(Patch(hits,(x,y,x+w,y+h),Image.fromarray(paper*255),stacked))
            taken.update(hits)
            continue
        # Preserve the two speakers in adjacent lobes with a shared opening.
        # Split at a real gutter, and measure inside each curved rim.
        if len(display)==2:
            first,second=sorted(display,key=lambda i:regions[i]['box'][0])
            l1,t1,r1,b1=regions[first]['box']
            l2,t2,r2,b2=regions[second]['box']
            if (l2-r1>=.055*w and min(b1,b2)-max(t1,t2)>.38*h
                    and all(regions[i].get('role')=='dialogue' for i in display)):
                mid=(l2+r1)//2-x
                gap=max(2,w//55)
                tile=Image.fromarray(crop.copy())
                bg=tuple(map(int,np.median(crop[field>0],axis=0)))
                mask=cv.dilate(ink,np.ones((3,3),np.uint8))&paper
                tile.paste(bg,(0,0,w,h),Image.fromarray(mask*255))
                for i,start,end in ((first,0,mid-gap),(second,mid+gap,w)):
                    area=paper[:,start:end]
                    if area.shape[1]<12:break
                    rect=inside_rect(area,(area.shape[1]//2,h//2))
                    if not rect:break
                    l,t,r,b=rect
                    style=dict(regions[i],align='center',angle=0,outline='',vertical=False,paper=True)
                    try:layer=render(style,r-l,b-t)
                    except (ValueError,OSError,cv.error):break
                    if layer.width>r-l or layer.height>b-t:break
                    letter_pass.place(render,tile,layer,(start+(l+r-layer.width)//2,(t+b-layer.height)//2))
                else:
                    patches.append(Patch(hits,(x,y,x+w,y+h),Image.fromarray(paper*255),tile))
                    taken.update(hits)
                    continue
        if large:continue
        if len(display)==1:
            sign=sign_columns(crop,ink,paper,a,render)
            if sign is not None:
                patches.append(Patch(hits,(x,y,x+w,y+h),Image.fromarray(paper*255),sign))
                taken.update(hits)
                continue
        if independent(regions,display):continue
        text=' '.join(' '.join(regions[i]['ko'].split()) for i in display)
        style=dict(a,ko=text,align='center',angle=0,outline='',vertical=False,role='dialogue',paper=True)
        if len(hits)==1 and a['vertical'] and b-t>1.65*(r-l):
            style.update(vertical=True,one_column=True)
        try:
            color=bytes.fromhex(style['ink'][1:])
            if len(color)!=3 or max(color)>140:continue
            layer=render(style,r-l,b-t)
        except (ValueError,OSError,cv.error):continue
        if layer.width>r-l or layer.height>b-t:continue
        tile=Image.fromarray(crop.copy())
        bg=tuple(map(int,np.median(crop[field>0],axis=0)))
        mask=cv.dilate(ink,np.ones((3,3),np.uint8)) & paper
        tile.paste(bg,(0,0,w,h),Image.fromarray(mask*255))
        letter_pass.place(render,tile,layer,((l+r-layer.width)//2,(t+b-layer.height)//2))
        if restore is not None:paper|=restore
        patches.append(Patch(hits,(x,y,x+w,y+h),Image.fromarray(paper*255),tile))
        taken.update(hits)
    return patches

def paint(result,patches):
    for patch in patches:
        result.paste(patch.tile,patch.rect,patch.mask)
