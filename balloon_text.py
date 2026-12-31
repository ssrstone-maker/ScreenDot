"""Place each Korean speech paragraph on one axis inside the restored balloon."""
import re
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw
import lettering
from contour_type import transcript

END='.!?！？…~♡♥'


def wraps(text,advance,width,height):
    """One balanced path per row count, retaining indices into the colour map."""
    n=len(text)
    total=advance[-1]
    for count in range(1,min(13,n//2+1)+1):
        target=max(1,(total-.22*(count-1))/count)
        if target*9>width+2 or count*10>height+2:continue
        states={0:(0,())}
        for k in range(count):
            following={}
            for i,(loss,path) in states.items():
                for j in range(i+1,n+1):
                    size=advance[j]-advance[i]
                    if size>target*2.05+.5:break
                    if text[j-1]==' ' or (j==n)!=(k==count-1):continue
                    cut=j<n and text[j]!=' '
                    if cut:
                        if j-i<2 or not re.fullmatch('[가-힣]{4}',text[j-2:j+2]):continue
                    line=text[i:j]
                    cost=loss+((size-target)/target)**2
                    if cut:
                        # Keep short words together. For a long compound, favour
                        # pairs of syllables and never strand a final particle.
                        word_length=len(text[i:].split()[0].rstrip(END))
                        cost+=2.8 if word_length>=6 else 3.8
                        if ' ' in line:cost+=1.1
                        if len(line)%2:cost+=.20
                        if j+2<n and text[j+2]==' ' and text[j+1] in '은는이가을를에도와과':cost+=1.2
                    if j-i==1:cost+=3.2
                    if re.search(r'[.!?！？] \S',line):cost+=2.4
                    if j<n and line[-1] in END:cost-=.35
                    if line.endswith((' 잘',' 더',' 꼭',' 좀',' 안',' 몇',' 그',' 할',' 될')):cost+=.62
                    if line.startswith(('수 ','줘','봐','있어','없어')):cost+=.38
                    if i and line.startswith(('시 ','때 ','중 ','분 ','개 ','등 ','후 ','전 ')):cost+=2.5
                    if j<n and text[j-1].isdigit() and text[j+1].isdigit():cost+=1.5
                    if i and text[i-1]==' ' and text[i] in '!?！？，.,':continue
                    dest=j+int(j<n and not cut)
                    if dest not in following or cost<following[dest][0]:
                        following[dest]=cost,path+((i,j,size),)
            states=following
            if not states:break
        if n in states:yield states[n]


def fit(mask,text,adv,limit):
    """Test whole rows against the contour. Every row shares the same centre."""
    h,w=mask.shape
    integral=cv.integral(np.uint8(~mask))
    clearance=cv.distanceTransform(np.pad(mask.astype('uint8'),1),cv.DIST_L2,3)[1:-1,1:-1]
    # Tails and isolated corners should have little influence on the centre.
    y,x=np.nonzero(mask)
    weights=clearance[y,x]**1.5
    if not len(y):return
    cx,cy=np.average(x,weights=weights),np.average(y,weights=weights)
    # Use the local middle of the usable rows as well as the balloon's
    # centroid. A long side lobe below the paragraph must not pull it sideways.
    density=mask.sum(1)
    moment=mask@np.arange(w,dtype=float)
    row_mass=np.r_[0,density.cumsum()]
    row_moment=np.r_[0,moment.cumsum()]
    best=None
    for loss,path in wraps(text,adv,w,h):
        count=len(path)
        widest=max(z[2] for z in path)
        lines=1+1.26*(count-1)
        quality=1-.37*loss/count-.014*count
        upper=min(int(w/widest),int(h/lines),limit)
        for em in range(upper,9,-max(1,upper//34)):
            if quality*em<=(best[0] if best else 0):break
            pitch=round(em*1.26)
            bh=em+(count-1)*pitch
            half=int(np.ceil(widest*em/2))
            if bh>h or 2*half>w:continue
            # Sample candidate centres and discard them as soon as any row
            # crosses the contour, including holes left by drawings.
            step=max(1,round(max(w,h)/66))
            xx=np.arange(half,w-half+1,step)
            yy=np.arange(0,h-bh+1,step)
            xs,ys=np.meshgrid(xx,yy)
            xs,ys=xs.ravel(),ys.ravel()
            for k,(_,_,width) in enumerate(path):
                side=int(np.ceil(width*em/2))
                top=ys+pitch*k
                bottom=top+em
                good=(integral[bottom,xs+side]-integral[top,xs+side] ==
                      integral[bottom,xs-side]-integral[top,xs-side])
                xs,ys=xs[good],ys[good]
                if not len(xs):break
            if not len(xs):continue
            local=(row_moment[ys+bh]-row_moment[ys])/(row_mass[ys+bh]-row_mass[ys])
            penalty=((xs-(.78*local+.22*cx))/w)**2+((ys+bh*.5-cy)/h)**2
            index=penalty.argmin()
            score=em*(quality-2.6*penalty[index])
            if not best or score>best[0]:
                best=score,em,path,int(xs[index]),int(ys[index]),pitch
    return best


def paragraph(parts,mask):
    data=transcript(parts)
    if not data:return
    text,inks=data
    if len(inks)!=len(text.replace(' ','')):return
    sizes=[a.get('em') or 16 for a in parts]
    limit=min(100,max(16,round(np.median(sizes)*1.28)))
    weight=min(900,max(700,round(np.median([a.get('weight') or 7 for a in parts])*100)))
    face=lettering.choose('Noto Sans KR',weight,text)
    if not face[1]:return
    metric=lettering.face(100,face)
    lengths={c:metric.getlength(c)/100 if c not in '！？' else .57 for c in set(text)}
    advance=[0.]
    for c in text:advance.append(advance[-1]+lengths[c])
    plan=fit(mask,text,advance,limit)
    if not plan:return
    _,em,path,cx,y,pitch=plan
    if em<max(10,min(40,np.median(sizes)*.57)):return
    h,w=mask.shape
    scale=3 if em<32 else 2
    if em<=22 and weight<800:
        # Measure again at the heavier weight. Never sacrifice the last
        # syllable to a wider glyph on a small speech balloon.
        heavier=lettering.choose('Noto Sans KR',800,text)
        check=lettering.face(100,heavier)
        if all(abs(check.getlength(c)-metric.getlength(c))*em/100<.5 for c in lengths):
            face=heavier
    font=lettering.face(em*scale,face)
    top,bottom=font.getbbox('한',anchor='ls')[1::2]
    layer=Image.new('RGBA',(w*scale,h*scale))
    draw=ImageDraw.Draw(layer)
    it=iter(inks)
    for k,(i,j,width) in enumerate(path):
        x=(cx-width*em*.5)*scale
        baseline=round((y+pitch*k+em*.5)*scale-(top+bottom)*.5)
        for c in text[i:j]:
            step=lengths[c]*em*scale
            if c!=' ':
                draw.text((round(x+(step-font.getlength(c))*.5),baseline),c,
                          anchor='ls',font=font,fill=next(it))
            x+=step
    layer=layer.resize((w,h),Image.Resampling.LANCZOS)
    if (np.asarray(layer)[:,:,3][~mask]>90).any():return
    return layer,dict(em=em,lines=[text[i:j] for i,j,_ in path],
                      direction='horizontal',axis=cx,leading=pitch)


def eligible(a):
    return (a.get('role')=='dialogue' and a.get('auto_margin') and a.get('speech')
            and a.get('flow')=='columns' and a.get('surface') in ('plain','art')
            and not any(a.get(key) for key in ('_pen','guards','ink_runs','fx'))
            and (not a.get('outline') or a['outline'].upper()=='#FFFFFF')
            and abs(a.get('angle',0))<=18 and (not a.get('emphasis') or a.get('occurrences')))


def field(pic,parts,blocked):
    from stroke_ownership import stencil,window
    boxes=[a['box'] for a in parts]
    l,t,r,b=zip(*boxes)
    em=np.median([a.get('em') or 16 for a in parts])
    q=window(pic,(min(l),min(t),max(r),max(b)),round(2.45*em))
    x,y,u,v=q
    if (u-x)*(v-y)>1400000 or min(u-x,v-y)<20:return
    raw=np.asarray(pic.crop(q),dtype='int16')
    tone=np.median(raw[stencil(q,boxes)],axis=0)
    if np.median(tone)<180:return
    delta=np.abs(raw-tone).max(2)
    # Tiny tinted flecks from paper texture should not force a paragraph
    # off-centre. Never bridge a rule, dark ink or a protected rectangle.
    paper=delta<30
    count,ids,stats,_=cv.connectedComponentsWithStats(np.uint8(~paper))
    small=(stats[:,4]<=6)&(stats[:,2]<=3)&(stats[:,3]<=3)
    small[0]=False
    paper=(paper|(small[ids]&(delta<70)))&~stencil(q,blocked)
    margin=max(3,round((.29 if em<20 else .39)*em))
    safe=cv.distanceTransform(np.pad(np.uint8(paper),1),cv.DIST_L2,5)[1:-1,1:-1]>margin
    labels=cv.connectedComponents(np.uint8(safe))[1]
    hits=np.bincount(labels[stencil(q,boxes)])
    if len(hits)<2:return
    mask=labels==(1+hits[1:].argmax())
    for part,(a,c,d,e) in zip(parts,boxes):
        # A halo that crossed the outline no longer belongs to the balloon.
        minimum=.28 if part.get('_bridged') and len(parts)>1 else .43
        if mask[c-y:e-y,a-x:d-x].mean()<minimum:return
    if mask.sum()>6*max(1,(max(r)-min(l))*(max(b)-min(t))):return
    l,t,w,h=cv.boundingRect(np.uint8(mask))
    return (x+l,y+t,x+l+w,y+t+h),mask[t:t+h,l:l+w]


def reflow(page,rows,protected,staged,patches,final,slots,scale):
    """Commit a paragraph atomically, or leave every existing placement intact."""
    if not any(eligible(a) for a in rows):return []
    pic=page if scale==1 else page.resize((page.width//scale,page.height//scale),Image.Resampling.BOX)
    items=final+slots
    pieces=[]
    for patch,index in patches:
        ids=list(patch.members)
        if all(eligible(rows[i]) for i in ids) and len({rows[i]['speech'] for i in ids})==1:
            pieces.append((ids,index))
    for rect,i,style in items:
        a=rows[i]
        if eligible(a) and style.get('ko')==a['ko'] and sum(j==i for _,j,_ in items)==1:
            pieces.append(([i],None))
    def compatible(first,second):
        a,b=rows[first[0][0]],rows[second[0][0]]
        if a['speech']==b['speech']:return True
        # An independently transcribed exclamation can share a field, but it
        # must remain a separate line preceding the longer utterance.
        return (len(first[0])==1 and len(a['ko'])<=5 and a['ko'].endswith(tuple(END))
                and a['box'][0]>=b['box'][2] and len(second[0])>1)
    pieces.sort(key=lambda p:-rows[p[0][0]]['box'][2])
    removed=set()
    replaced=set()
    metrics=[]
    def place(bundle):
        ids=[i for group,_ in bundle for i in group]
        if len(ids)>16 or len(set(ids))!=len(ids):return
        parts=[rows[i] for i in ids]
        omit={idx for _,idx in bundle if idx is not None}
        blocked=list(protected)+[a['box'] for i,a in enumerate(rows) if i not in ids]
        blocked.extend(q for q,j,_ in items if j not in ids)
        blocked.extend(q for a in rows for q in a.get('guards',[]))
        for j,(layer,(x,y)) in enumerate(staged.overlays):
            if j in omit or j in removed:continue
            bounds=layer.getbbox()
            if bounds:
                l,t,r,b=bounds
                blocked.append(((x+l)//scale,(y+t)//scale,(x+r+scale-1)//scale,(y+b+scale-1)//scale))
        candidate=field(pic,parts,blocked)
        if not candidate:return
        rect,mask=candidate
        # A white halo can disappear only into a white balloon. On tinted
        # stock preserve the original decorated lettering.
        if any(a.get('outline') for a in parts):
            paper=np.asarray(pic.crop(rect))[mask]
            if len(parts)<2 or not len(paper) or np.percentile(paper.min(1),2)<245:return
        resolved=paragraph(parts,mask)
        if not resolved:return
        layer,info=resolved
        if len({a['speech'] for a in parts})>1 and info['lines'][0]!=parts[0]['ko'].strip():return
        x,y,r,b=rect
        if scale!=1:
            layer=layer.resize(((r-x)*scale,(b-y)*scale),Image.Resampling.LANCZOS)
        for i in ids:rows[i]['contour_layout']=dict(info,axis=x+info['axis'])
        removed.update(omit)
        replaced.update(ids)
        staged.overlays.append((layer,(x*scale,y*scale)))
        metrics.append((ids,rect,mask))
        return True

    for j,p in enumerate(pieces):
        if set(p[0])&replaced:continue
        others=[z for z in pieces[j+1:] if not replaced.intersection(z[0]) and compatible(p,z)]
        if others and place([p,*others]):continue
        if p[1] is not None:place([p])
    if replaced:
        final[:]=[item for item in final if item[1] not in replaced]
        slots[:]=[item for item in slots if item[1] not in replaced]
        staged.overlays[:]=[v for j,v in enumerate(staged.overlays) if j not in removed]
    return metrics
