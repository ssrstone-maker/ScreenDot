"""Equal-pitch manuscript columns on connected, clear paper."""
import re
import cv2 as cv
import numpy as np
from PIL import Image
from contour_type import manuscript
from stroke_ownership import stencil


def breaks(text,capacities):
    """Minimise broken words and ragged ends, using the same pitch as manuscript."""
    total=len(text)
    if total>320:return
    marks={0:(0,[])}
    for limit in capacities:
        nxt={}
        for start,(score,lines) in marks.items():
            size=0
            for j in range(start,total):
                c=text[j]
                size+=.23 if c==' ' else 1
                if size>limit:break
                if c in ' 「':continue
                end=j+1
                word=end==total or text[end]==' '
                if not word and text[end] in '!?.,」…！':continue
                if end<total and text[end]==' ':end+=1
                cost=score+5*(1-size/limit)**2+(0 if word else 6)+(2 if size<2 else 0)
                if end not in nxt or cost<nxt[end][0]:
                    nxt[end]=(cost,lines+[text[start:j+1]])
        marks=nxt
        if not marks:return
    return marks.get(total)


def groups(rows,indices):
    groups=[]
    for i in sorted(indices,key=lambda i:-sum(rows[i]['box'][::2])):
        a=rows[i]
        if not (a.get('_pen') and a.get('vertical') and a.get('auto_margin')
                and a.get('style_group') and a.get('role')=='text'
                and a.get('flow')=='columns' and a.get('surface')=='plain'
                and not any(a.get(k) for k in ('guards','angle','fx','ink_runs','outline','emphasis'))
                and re.fullmatch('#[a-fA-F0-9]{6}',a.get('ink') or '')
                and re.fullmatch(r'[가-힣 ?!.,…「」~！]+',a['ko'])):continue
        l,t,r,b=a['box']
        for group in groups:
            other=rows[group[-1]]
            x,y,u,v=other['box']
            width=(r-l+u-x)/2
            if (a['style_group']==other['style_group'] and a.get('face')==other.get('face')
                    and abs(t-rows[group[0]]['box'][1])<.65*width
                    and -.65*width<=x-r<=.52*width
                    and max(abs(c-d) for c,d in zip(bytes.fromhex(a['ink'][1:]),
                                                    bytes.fromhex(other['ink'][1:])))<=10):
                group.append(i)
                break
        else:groups.append([i])
    return [g for g in groups if 3<=len(g)<=14]


def reflow(page,rows,protected,stage,pens,scale):
    indices={i:j for j,i in pens}
    output=[]
    for ids in groups(rows,indices):
        parts=[rows[i] for i in ids]
        left,top,right,bottom=zip(*(a['box'] for a in parts))
        x,y,r,b=min(left),round(np.median(top)),max(right),max(bottom)
        step=(r-x)/len(ids)
        if not 14<=step<=58 or not 2.6*step<=b-y<=550 or not all(
                abs((c+d)/2-(r-(k+.5)*step))<=.49*step for k,(c,d) in enumerate(zip(left,right))):continue
        text=' '.join(' '.join(a['ko'].split()) for a in parts)
        if len(text)<3*len(ids):continue
        rect=x,y,r,b
        mask=np.asarray(page.crop(tuple(k*scale for k in rect)).resize((r-x,b-y),Image.Resampling.BOX))
        ok=(mask.min(2)>190)&(np.ptp(mask,axis=2)<54)
        blocked=list(protected)+[a['box'] for i,a in enumerate(rows) if i not in ids and i not in indices]
        blocked.extend(q for a in rows for q in a.get('guards',[]))
        omit={indices[i] for i in ids}
        for j,(im,(u,v)) in enumerate(stage.overlays):
            if j in omit:continue
            bound=im.getbbox()
            if bound:
                l,t,w,h=bound
                blocked.append(((u+l)//scale,(v+t)//scale,(u+w+scale-1)//scale,(v+h+scale-1)//scale))
        ok=cv.erode(np.uint8(ok&~stencil(rect,blocked)),np.ones((3,3),np.uint8))>0
        centres=[round((len(ids)-k-.5)*step) for k in range(len(ids))]
        best=None
        for em in range(round(min(step*.85,np.median([a.get('em') or step for a in parts])*1.18)),
                        max(9,round(step*.38)),-1):
            half=min(int((step-1)/2),round(em*.56))
            caps=[]
            moved=[]
            for c in centres:
                reach=max(0,int(step/2)-half)
                def height(d):
                    stop=np.flatnonzero(~ok[:,d-half:d+half].all(1))
                    return int(stop[0]) if len(stop) else b-y
                chosen=max(range(c-reach,c+reach+1),key=lambda d:height(d)-2*abs(d-c))
                moved.append(chosen)
                caps.append((height(chosen)-1)/(em*1.04))
            plan=breaks(text,caps)
            if plan:
                cost,lines=plan
                rank=em-cost*.32
                if best is None or rank>best[0]:best=(rank,em,lines,half,moved)
        if not best:continue
        _,em,lines,half,centres=best
        if ''.join(text.split())!=''.join(''.join(lines).split()):continue
        stamps=[]
        ink=np.zeros_like(ok)
        for a,line,c in zip(parts,lines,centres):
            style=dict(a,ko=line,_column_em=em*scale/1.12,_pitch=1.04)
            layer=manuscript(style,2*half*scale,(b-y)*scale)
            if layer is None or layer.height>(b-y)*scale:break
            u=c*scale-layer.width//2
            if u<0 or u+layer.width>(r-x)*scale:break
            pos=(x*scale+u,y*scale)
            ink[:(layer.height+scale-1)//scale,c-half:c+half]=True
            stamps.append((layer,pos))
        if len(stamps)!=len(ids) or (ink&~ok).any():continue
        for i,stamp in zip(ids,stamps):
            stage.overlays[indices[i]]=stamp
            rows[i]['contour_layout']=dict(direction='vertical',lines=lines,em=em,leading=round(step))
            rows[i]['_family']='Gaegu'
        output.append((ids,rect,ink))
    return output
