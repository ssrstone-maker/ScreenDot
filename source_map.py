"""Find lines again from the source bitmap. Matching has no access to prior boxes."""
from difflib import SequenceMatcher
import re
import unicodedata
import numpy as np
import cv2 as cv


def key(s):
    return re.sub(r'[\W_]', '', unicodedata.normalize('NFKC',s)).casefold()


def area(q):
    l,t,r,b=q
    return (r-l)*(b-t)


def common(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def union(boxes):
    return tuple(f(col) for col,f in zip(zip(*boxes),(min,min,max,max)))


def detect(pic,language='일본어',cancel=lambda:False):
    import vision
    engine={'영어':'en','중국어':'ch'}.get(language,'japan')
    base=vision.OCR
    models=vision.BASE/'models/ocr'
    rgb=np.asarray(pic)
    files=[models/'ppv5-det.onnx',base/'ch_PP-OCRv4_det_infer.onnx']
    manga=engine=='japan' and (models/'decoder_model_quantized.onnx').is_file()
    lines=[]
    for path in files:
        if not path.is_file() or cancel():continue
        for x,y,r,b in vision._detections(rgb,path):
            if cancel():return []
            p=min(r-x,b-y)
            if p<2.2 or max(r-x,b-y)<5:continue
            d=.49*p
            q=(max(0,round(x-d)),max(0,round(y-d)),min(pic.width,round(r+d)),min(pic.height,round(b+d)))
            if any(common(q,z)>.60*max(area(q),area(z)) for z,_ in lines):continue
            lines.append((q,[]))
            if len(lines)>=260:break
        if len(lines)>=260:break
    for q,words in lines:
        if cancel():return []
        l,t,r,b=q
        tile=rgb[t:b,l:r]
        tall=b-t>1.35*(r-l)
        if (base/(engine+'_PP-OCRv4_rec_infer.onnx')).is_file():
            words.append(vision.read(np.rot90(tile) if tall else tile,engine)[0])
        if manga and (tall or (len(lines)<50 and min(r-l,b-t)>8)):
            words.append(vision.vertical(tile))
    return lines


def chains(lines):
    """Read down columns from right to left or join consecutive horizontal runs."""
    for i,(box,words) in enumerate(lines):
        l,t,r,b=box
        vertical=b-t>1.38*(r-l)
        yield (i,),box,words
        for mode in (('column',) if vertical else ('stack','inline')):
            ids=[i]
            for _ in range(22 if mode=='stack' else 8):
                x,y,u,v=lines[ids[-1]][0]
                options=[]
                for j,(q,_) in enumerate(lines):
                    if j in ids:continue
                    a,c,e,f=q
                    if mode=='column':
                        if not f-c>1.2*(e-a) or not -.4*(u-x)<=x-e<.84*(u-x):continue
                        if abs(c-y)>.97*max(u-x,e-a) or not .45<(e-a)/(u-x)<2.1:continue
                        loss=abs(x-e)+abs(c-y)
                    elif mode=='stack':
                        if not e-a>f-c or not -.56*(v-y)<=c-v<.79*(v-y):continue
                        if min(e,u)-max(x,a)<.33*min(u-x,e-a) or not .4<(f-c)/(v-y)<2.4:continue
                        loss=abs(c-v)+.12*abs(x-a)
                    else:
                        if not -.95*(v-y)<=a-u<1.15*(v-y) or e<=u:continue
                        if abs(c+f-y-v)>.62*(v-y) or not .55<(f-c)/(v-y)<1.8:continue
                        loss=abs(a-u)+abs(c-y)
                    options.append((loss,j))
                if not options:break
                ids.append(min(options)[1])
                yield tuple(ids),union(lines[j][0] for j in ids),[
                    ''.join(lines[j][1][k] if lines[j][1] else '' for j in ids) for k in (0,-1)]


def matches(lines,strings):
    """Assign each physical occurrence at most once. Repeats retain reading order."""
    choices=[]
    targets=[key(s) for s in strings]
    for ids,q,words in chains(lines):
        for w in set(map(key,words)):
            if not w:continue
            for i,s in enumerate(targets):
                if not s or not .48<=len(w)/len(s)<=1.65:continue
                if not set(w).intersection(s):continue
                m=SequenceMatcher(None,s,w,autojunk=False)
                score=m.ratio()
                if len(s)>=7 and s[:3]==w[:3] and min(len(s),len(w))>=6:score=max(score,.51)
                if score<.49 or (min(len(s),len(w))<2 and score<1 and not s.startswith(w)):continue
                if len(ids)>1 and score<.58 and len(ids)<6:continue
                # Empty OCR neighbours provide no support for enlarging a
                # match and can include whole portions of the artwork.
                if len(ids)>1 and any(not any(key(text) for text in lines[k][1]) for k in ids):continue
                choices.append((-score-.012*min(len(s),12),i,q[1]//8,q[0],ids,q))
    mapping={}
    used=set()
    for score,i,_,_,ids,q in sorted(choices):
        if i in mapping or used.intersection(ids):continue
        if any(common(q,z)>.58*min(area(q),area(z)) for z in mapping.values()):continue
        mapping[i]=q
        used.update(ids)
    return mapping


def color_runs(pic,ink):
    # Detect repeated outlined lettering from its fill and the surrounding rim.
    rgb=np.asarray(pic)
    hue=cv.cvtColor(np.uint8([[ink]]),cv.COLOR_RGB2HSV)[0,0,0]
    hsv=cv.cvtColor(rgb,cv.COLOR_RGB2HSV)
    diff=abs(hsv[:,:,0].astype(np.int16)-int(hue))
    fill=(np.minimum(diff,180-diff)<9)&(hsv[:,:,1]>100)&(hsv[:,:,2]>125)
    rim=rgb.max(2)<126
    count,labels,stats,_=cv.connectedComponentsWithStats(np.uint8(fill))
    near=cv.dilate(np.uint8(rim),np.ones((5,5),np.uint8))>0
    dark=np.bincount(labels[near],minlength=count)
    valid=(stats[:,4]>=5)&(dark>=.17*stats[:,4])
    valid[0]=False
    seed=valid[labels]
    if not seed.any():return []
    span=max(3,min(15,round(float(np.median(stats[valid,3]))*.90)))
    closed=cv.dilate(np.uint8(seed),np.ones((max(3,span//2),span+2),np.uint8))
    n,ids,groups,_=cv.connectedComponentsWithStats(closed)
    result=[]
    for j,(x,y,w,h,size) in enumerate(groups[1:].tolist(),1):
        if not 9<=h<160 or w<12:continue
        current=seed[y:y+h,x:x+w]&(ids[y:y+h,x:x+w]==j)
        if current.sum()<24:continue
        l,t,r,b=x,y,x+w,y+h
        for k,q in enumerate(result):
            a,c,e,f=q
            if min(f,b)-max(c,t)>.38*min(f-c,b-t) and max(a,l)-min(e,r)<1.1*max(f-c,b-t):
                result[k]=union([q,(l,t,r,b)])
                break
        else:result.append((l,t,r,b))
    return sorted(result,key=lambda q:(q[1],q[0]))


def pigment(pic,ink,count):
    """Find isolated coloured lettering with a pale rim, including single logotypes."""
    rgb=np.asarray(pic)
    near=cv.inRange(rgb,tuple(max(0,z-43) for z in ink),tuple(min(255,z+43) for z in ink))
    fused=cv.morphologyEx(near,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _,_,stats,_=cv.connectedComponentsWithStats(fused)
    pieces=[]
    for l,t,w,h,n in stats[1:].tolist():
        if min(w,h)<10 or n<90 or not .18<n/(w*h)<.94:continue
        pieces.append((l,t,l+w,t+h,n))
    if not pieces:return
    pieces.sort(key=lambda s:-s[-1])
    l,t,r,b,n=pieces[0]
    if count==1 and (not .58<(r-l)/(b-t)<1.6 or any(z[-1]>.68*n and .58<(z[2]-z[0])/(z[3]-z[1])<1.6 for z in pieces[1:])):return
    for x,y,u,v,size in pieces[1:count]:
        if size<.41*n or min(v,b)-max(y,t)<.70*(b-t) or max(x,l)-min(u,r)>.32*(b-t):continue
        l,t,r,b=union([(l,t,r,b),(x,y,u,v)])
    if not .52*count<(r-l)/(b-t)<1.6*count:return
    p=max(2,round(.09*(b-t)))
    q=max(0,l-p),max(0,t-p),min(pic.width,r+p),min(pic.height,b+p)
    if (np.asarray(pic.crop(q)).min(2)>206).mean()>.09:return q


def assign(pic,lines,entries):
    # Only text and visual attributes are available here, never old geometry.
    src=[a['source'] for a in entries]
    import pigment_rows
    lines=pigment_rows.split_joined(pic,entries,lines)
    found=matches(lines,src)
    pigment_rows.recover(pic,entries,found)
    import column_flow
    column_flow.recover(pic,entries,lines,found)
    for s in dict.fromkeys(src):
        same=[i for i,x in enumerate(src) if x==s and i not in found]
        if len(same)<3:continue
        a=entries[same[0]]
        if a['role']!='effect' or any(entries[j]!=a for j in same):continue
        if not all(re.fullmatch('#[0-9a-fA-F]{6}',a[k]) for k in ('ink','outline')):continue
        ink,rim=(tuple(bytes.fromhex(a[k][1:])) for k in ('ink','outline'))
        if min(np.ptp(ink),np.ptp(rim))<60:continue
        hits=pigment_rows.repeated(pic,ink,rim,len(same))
        if hits and all(common(q,z)<.30*area(q) or (entries[j]['role']=='dialogue' and area(z)>12*area(q))
                        for q in hits for j,z in found.items()):
            found.update(zip(same,hits))
    for i,s in enumerate(src):
        if i in found and len(s.splitlines())>=5:
            matched=sum(common(q,found[i])>.7*area(q) for q,w in lines)
            if matched<len(s.splitlines()):del found[i]
    def free(q):
        return not any(common(q,z)>.42*min(area(q),area(z)) for z in found.values())
    for i,a in enumerate(entries):
        if i in found:continue
        same=[j for j,s in enumerate(src) if s==src[i] and j not in found]
        if not re.fullmatch('#[a-fA-F0-9]{6}',a['ink']):continue
        ink=tuple(bytes.fromhex(a['ink'][1:]))
        if a['outline'].upper()=='#FFFFFF' and np.ptp(ink)>64 and len(key(src[i]))<=8:
            q=pigment(pic,ink,len(key(src[i])))
            if q and free(q):
                found[i]=q
                continue
        if len(same)==2 and a['role']=='effect' and np.ptp(ink)>80 and a['outline']:
            runs=[q for q in color_runs(pic,ink) if free(q)]
            pairs=[(q,z) for q,z in zip(runs,runs[1:]) if
                   .65<area(q)/area(z)<1.54 and abs(q[0]-z[0])<.28*(q[2]-q[0])
                   and abs(q[3]-z[1])<.37*(q[3]-q[1])]
            if len(pairs)==1:
                found.update(zip(same,pairs[0]))
                continue
        if len(same)==2 and a['role']=='effect' and 15<=abs(a['angle'])<65:
            # A vertical pair of sloping effects is often detected as one block.
            options=[q for q,w in lines if free(q) and 1.18<(q[3]-q[1])/(q[2]-q[0])<2.7
                     and max((len(key(s)) for s in w),default=0)==2*len(key(src[i]))]
            if len(options)==1:
                x,y,r,b=options[0]
                mid=(y+b)//2
                found[same[0]]=(x,y,r,mid)
                found[same[1]]=(x,mid,r,b)
                continue
        copies=[q for j,q in found.items() if src[j]==src[i]]
        if copies:
            l,t,r,b=copies[0]
            candidates=[q for q,w in lines if free(q) and abs(q[1]-t)<.7*(b-t)
                        and .84<(q[2]-q[0])/(r-l)<1.19 and .74<(q[3]-q[1])/(b-t)<1.35
                        and any(len(key(s))>=.56*len(key(src[i])) and key(s)[:1]==key(src[i])[:1] for s in w)]
            if len(candidates)==1:found[i]=candidates[0]
    # Two short vertical effects are often unreadable individually.
    # Recover only one unambiguous pair of similarly spaced OCR columns,
    # bracketed in reading order and supported by actual ink in both.
    for i,a in enumerate(entries[:-1]):
        if i in found or i+1 in found or i-1 not in found or i+2 not in found:continue
        both=entries[i:i+2]
        if any(z['role']!='effect' or not z.get('vertical') or z['angle'] or z['outline'] or
               not 1<len(z['source'])<=6 or not re.fullmatch('#[a-fA-F0-9]{6}',z['ink']) for z in both):continue
        if a['ink']!=both[1]['ink']:continue
        right,left=found[i-1],found[i+2]
        if left[2]>=right[0] or min(right[3],left[3])<=max(right[1],left[1]):continue
        columns=[q for q,_ in lines if free(q) and left[2]<=q[0]<q[2]<=right[0] and
                 min(left[1],right[1])<=q[1] and q[3]<=max(left[3],right[3]) and
                 q[3]-q[1]>=18 and 1.5<(q[3]-q[1])/(q[2]-q[0])<6]
        if len(columns)!=2:continue
        p,q=sorted(columns)
        if not .67<(p[3]-p[1])/(q[3]-q[1])<1.5 or abs(p[1]-q[1])>.32*(p[3]-p[1]):continue
        if abs(q[0]-p[2])>.55*(p[2]-p[0]):continue
        mid=(p[2]+q[0])//2
        # Use both baselines and the common centre seam. The last short
        # stroke can fall below the shorter of two neighbouring OCR boxes.
        bottom=max(p[3],q[3])
        pair=[(mid,q[1],q[2],bottom),(p[0],p[1],mid,bottom)]
        ink=tuple(bytes.fromhex(a['ink'][1:]))
        if all(.025<(np.max(abs(np.asarray(pic.crop(z)).astype(np.int16)-ink),2)<78).mean()<.52 for z in pair):
            found.update(zip((i,i+1),pair))
    # Low-resolution handwritten columns can be illegible individually.
    # Require both the source's line count and its opening words to agree.
    for i,s in enumerate(src):
        length=len(s.splitlines())
        if i in found or length<5:continue
        choices=[]
        for ids,q,words in chains(lines):
            if len(ids)!=length or not free(q):continue
            start=key(s.splitlines()[0])
            if len(start)<5:continue
            score=max(SequenceMatcher(None,start,key(w)[:len(start)]).ratio() for w in words)
            if score>=.52:choices.append((score,q,ids))
        if not choices:continue
        _,q,ids=max(choices)
        found[i]=q
        prev=ids[0]
        for j in range(i-1,max(-1,i-3),-1):
            if j in found or entries[j]['role']!='caption':break
            l,t,r,b=lines[prev][0]
            matches_above=[k for k,(z,_) in enumerate(lines) if free((z[0],z[1],z[2],t)) and abs(z[0]-l)<.25*(r-l)
                       and -.80*(b-t)<t-z[3]<.6*(b-t) and z[1]<t and z[2]-z[0]>.62*(r-l)]
            if not matches_above:break
            prev=max(matches_above,key=lambda k:lines[k][0][1])
            a,c,e,f=lines[prev][0]
            found[j]=a,c,e,min(f,t)
    # Same-row duplicates should follow the reading order of the page.
    for s in set(src):
        copies=[i for i in found if src[i]==s]
        if len(copies)<2:continue
        rects=[found[i] for i in copies]
        if max(q[1] for q in rects)<min(q[3] for q in rects):
            found.update(zip(sorted(copies),sorted(rects)))
    for i,q in list(found.items()):
        a=entries[i]
        if a['role']!='logo' or not re.fullmatch('#[a-fA-F0-9]{6}',a['outline']):continue
        color=tuple(bytes.fromhex(a['outline'][1:]))
        if np.ptp(color)<65:continue
        x,y,u,v=q
        if u-x<2*(v-y):continue
        # Follow the outline along the line, stopping at a real gap.
        p=min(v-y,80)
        start=max(0,x-p)
        cut=pic.crop((start,y,min(pic.width,u+p),v))
        rim=np.max(abs(np.asarray(cut).astype(np.int16)-color),2)<48
        active=cv.morphologyEx(np.uint8(rim.sum(0)>1)[None],cv.MORPH_CLOSE,np.ones((1,5),np.uint8))[0]
        l,r=x-start,u-start
        while l and active[l-1]:l-=1
        while r<len(active) and active[r]:r+=1
        found[i]=start+l,y,start+r,v
    return found


def include_ends(pic,regions,found,inventory):
    """Keep an independently read first/last syllable on the same line.

    Only for a fresh response. An old edit's refs and coordinates may be stale.
    Require agreement on the full line, the fragment, ink and reading axis.
    """
    hints={v['id']:v for v in inventory}
    for i,q in list(found.items()):
        a=regions[i]
        s=key(a['source'])
        if len(s)<3 or abs(a.get('angle') or 0)>8 or not re.fullmatch('#[0-9a-fA-F]{6}',a.get('ink') or ''):continue
        old=a['box']
        if area(old)<=0 or common(q,old)<.62*area(old):continue
        axis=int(bool(a.get('vertical')))
        lo,hi=axis,axis+2
        length=q[hi]-q[lo]
        thickness=q[3-axis]-q[1-axis]
        if length<1.6*thickness:continue
        pad=max(2,min(10,round(thickness*.12)))
        refs=[hints[j] for j in a.get('refs',[]) if j in hints]
        def reads(v):
            return {key(v.get(k,'') or '') for k in ('text','alt')} - {''}
        # Graphic marks on a logo can shift an otherwise credible match to
        # one side. Recover the fresh extent only with independent evidence
        # of both the missing end and matching foreground on that side.
        if (not axis and a.get('role')=='logo' and a.get('outline')
                and .75*length<old[2]-old[0]<1.3*length and not a.get('guards')):
            for start in (False,True):
                gap=(q[0]-old[0]) if start else (old[2]-q[2])
                if not .055*length<gap<.29*length:continue
                strip=(old[0] if start else q[2],max(q[1],old[1]),
                       q[0] if start else old[2],min(q[3],old[3]))
                if not any(v.get('votes',0)>=2 and common(strip,v['box'])>.55*area(strip)
                           and any(2<=len(t)<len(s) and (s.startswith(t) if start else s.endswith(t))
                                   for t in reads(v)) for v in refs):continue
                if any(common(strip,found.get(j,row['box']))>.2*area(strip)
                       for j,row in enumerate(regions) if i!=j):continue
                ink=tuple(bytes.fromhex(a['ink'][1:]))
                tile=np.asarray(pic.crop(strip).convert('RGB'),np.int16)
                if .045<(np.max(abs(tile-ink),2)<55).mean()<.68:
                    q=found[i]=tuple(old)
                    break
        if not any(s in reads(v) and common(q,v['box'])>=.65*area(q) for v in refs):continue
        for v in refs:
            p=v['box']
            if (v.get('votes',0)<2 or area(p)<=0 or area(p)>150000
                    or common(old,p)<.9*area(p) or common(q,p)>.4*area(p)):continue
            start=p[lo]<q[lo]
            if not any(len(t)<=len(s)//2 and (s.startswith(t) if start else s.endswith(t))
                       for t in reads(v)):continue
            if not q[1-axis]<(p[1-axis]+p[3-axis])/2<q[3-axis]:continue
            change=list(q)
            if start:change[lo]=max(old[lo],p[lo]-pad)
            else:change[hi]=min(old[hi],p[hi]+pad)
            if not length<change[hi]-change[lo]<=1.28*length:continue
            others=(found.get(j,row['box']) for j,row in enumerate(regions) if j!=i)
            if any(common(change,z)>common(q,z) for z in others):continue
            if any(common(p,g) for g in a.get('guards',[])):continue
            ink=tuple(bytes.fromhex(a['ink'][1:]))
            tile=np.asarray(pic.crop(p).convert('RGB'),np.int16)
            if .025<(np.max(abs(tile-ink),2)<55).mean()<.60:
                q=found[i]=tuple(change)


def retain_strokes(pic,regions,found):
    """A fresh alignment must not bisect a continuous stroke of the supplied colour."""
    import cv2 as cv
    for i,q in list(found.items()):
        a=regions[i]
        old=a['box']
        if (not a.get('auto_margin') or a.get('angle') or a.get('guards')
                or a.get('outline') or a.get('role') not in ('title','logo','caption','text')
                or not re.fullmatch('#[0-9a-fA-F]{6}',a.get('ink') or '')
                or not 0<area(old)<=1200000 or common(q,old)<.76*area(old)):continue
        axis=int(bool(a.get('vertical')))
        height=q[3-axis]-q[1-axis]
        if height<14 or q[axis+2]-q[axis]<1.8*height:continue
        ink=tuple(bytes.fromhex(a['ink'][1:]))
        for start in (True,False):
            side=axis if start else axis+2
            gap=(q[side]-old[side])*(1 if start else -1)
            if not 2<=gap<=.6*height:continue
            p=list(q)
            p[side]=old[side]
            others=[found.get(j,row['box']) for j,row in enumerate(regions) if i!=j]
            if any(common(p,z)>common(q,z) for z in others):
                # Keep a neighbouring, independently aligned line clear.
                # Trim only blank padding added by the new alignment.
                cross=1-axis
                p[cross]=max(p[cross],old[cross])
                p[cross+2]=min(p[cross+2],old[cross+2])
                if height-(p[cross+2]-p[cross])>max(4,.06*height) or any(common(p,z) for z in others):continue
                first,last=list(q),list(q)
                first[cross+2]=p[cross]
                last[cross]=p[cross+2]
                if any(np.any(np.abs(np.asarray(pic.crop(tuple(band)),np.int16)-ink).max(2)<46)
                       for band in (first,last) if area(band)>0):continue
            tile=np.asarray(pic.crop(tuple(p)).convert('RGB'),np.int16)
            if axis:tile=tile.transpose(1,0,2)
            if not start:tile=tile[:,::-1]
            mask=(np.abs(tile-ink).max(2)<46)
            ground=tile[~mask]
            if not .06<mask.mean()<.78:continue
            base=np.median(ground,axis=0)
            if max(abs(base-ink))<85 or (abs(ground-base).max(1)<30).mean()<.8:continue
            # Reject separate marks and rules. Require an attached component
            # extending appreciably on both sides of the proposed cut.
            stats=cv.connectedComponentsWithStats(np.uint8(mask),8)[2][1:]
            edges=[x for x,y,w,h,n in stats if x<gap and x+w>=gap+.14*height
                   and h>=.18*height and n>.018*height**2 and w<2.1*height]
            if edges:
                p[side]=int(old[side]+max(0,min(edges)-2)*(1 if start else -1))
                q=found[i]=tuple(p)


def relocate(pic,regions,language='일본어',cancel=lambda:False,*,strict=True,lines=None,inventory=()):
    if lines is None:lines=detect(pic,language,cancel)
    attributes=[{k:a.get(k,'') for k in ('source','ink','outline','angle','role','vertical')} for a in regions]
    found=assign(pic,lines,attributes)
    if not strict:
        import column_flow
        import layout_proof
        column_flow.select(pic,regions,found)
        found={i:q for i,q in found.items() if layout_proof.safe_move(pic,regions[i],q,regions)}
        if inventory:include_ends(pic,regions,found,inventory)
        retain_strokes(pic,regions,found)
        import glyph_repair
        glyph_repair.compare_bounds(pic,regions,found)
    updated=[]
    for i,a in enumerate(regions):
        z={k:v for k,v in a.items() if k not in ('left','top','right','bottom','box','placement_note','unlocated','reidentified')}
        if i in found:
            z.update(box=found[i],reidentified=True)
        elif strict or a.get('unlocated'):
            z.update(box=(0,0,0,0),unlocated=True)
        else:
            # A new request on a PC without OCR can still use its newly
            # returned positions. Never use this path when redoing old work.
            z.update(box=a['box'])
        if not strict and a.get('auto_margin') and not a.get('unlocated'):
            z['source_bounds']=tuple(a['box'])
        else:
            z.pop('source_bounds',None)
        updated.append(z)
    return updated
