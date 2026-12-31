"""Respace verified line fragments on a single sheet of printed stock."""
import re
import numpy as np
from PIL import Image
import cv2 as cv

def bands(pic,regions,guard,skip):
    import api_typeset as ts
    candidates=[]
    for i,a in enumerate(regions):
        l,t,r,b=a['box']
        if (i in skip or not a.get('auto_margin') or a.get('role')!='caption' or
                a['vertical'] or a['angle'] or a['outline'] or ts.preserve(a) or
                not 6<=b-t<=27 or r-l<2*(b-t) or not re.search('[가-힣]',a['ko'])):continue
        c=ts.color(a['ink'])
        if c and max(c)<120:candidates.append((i,l,t,r,b))
    chains=[]
    for item in sorted(candidates,key=lambda p:p[1]):
        i,l,t,r,b=item
        for chain in chains:
            _,x,y,u,v=chain[-1]
            if (-.22*(b-t)<=l-u<=.86*(b-t) and abs(y-t)+abs(v-b)<=.36*(b-t)
                    and abs(chain[0][2]-t)<=.2*(b-t)):
                chain.append(item)
                break
        else:chains.append([item])
    for chain in chains:
        if len(chain)<2:continue
        ids=[item[0] for item in chain]
        first=regions[ids[0]]
        widths=[(r-l)/max(1,len(''.join(regions[i]['ko'].split()))) for i,l,t,r,b in chain]
        if max(widths)<1.5*min(widths) and all('\n' not in regions[i]['ko'] for i in ids):continue
        l=chain[0][1];r=chain[-1][3]
        t=min(p[2] for p in chain);b=max(p[4] for p in chain)
        rect=l,t,r,b
        if not (0<=l<r<=pic.width and 0<=t<b<=pic.height and r-l<=5000):continue
        if any(ts.overlap(rect,q) for q in guard) or any(
                ts.overlap(rect,z['box']) for j,z in enumerate(regions) if j not in ids):continue
        tile=pic.crop(rect)
        a=np.asarray(tile)
        paper=np.percentile(a.reshape(-1,3),80,axis=0)
        if min(paper)<214 or (np.max(abs(a-paper),2)<19).mean()<.36:continue
        mask=(np.max(abs(a-paper),2)>24).astype('uint8')
        if (mask.mean(1)>.91).any() or mask.mean()>.62:continue
        if (np.ptp(a,axis=2)>58).mean()>.018:continue
        line='  '.join(' '.join(regions[i]['ko'].split()) for i in ids)
        if len(line)>500:continue
        # Borrow blank line ends only inside a neighbouring line's measure.
        peers=[q['box'] for q in regions if q.get('role')=='caption' and
               0<=max(t-q['box'][3],q['box'][1]-b)<=(b-t)*2 and
               q['box'][0]<=l<r<=q['box'][2] and q['box'][2]-q['box'][0]<=1.6*(r-l)]
        if peers:
            left,_,right,_=max(peers,key=lambda q:q[2]-q[0])
            trial=(left,t,right,b)
            ends=np.concatenate((np.asarray(pic.crop((left,t,l,b))),np.asarray(pic.crop((r,t,right,b)))),axis=1)
            if (ends.size and ends.min()>195 and not any(ts.overlap(trial,q) for q in guard)
                    and not any(ts.overlap(trial,z['box']) for j,z in enumerate(regions) if j not in ids)):
                rect=trial
                a=np.asarray(pic.crop(rect))
                mask=np.pad(mask,((0,0),(l-left,right-r)))
        panel=Image.fromarray(cv.inpaint(a,mask,2,cv.INPAINT_NS))
        yield ids,rect,panel,rect,dict(first,ko=line,align='center',single_line=True,rows=1,box=rect)
def attach_particles(items,guard,fit):
    """Join line-initial Korean particles to a preceding Japanese title row."""
    places=list(items)
    def title(a):
        return a.get('role')=='title' and not a.get('vertical') and abs(a.get('angle',0))<=6
    def hits(q,z):
        return min(q[2],z[2])>max(q[0],z[0]) and min(q[3],z[3])>max(q[1],z[1])
    for part in items:
        (x,y,r,b),i,a=part
        if (not title(a) or a.get('source','').strip() not in ('が','を','に','は','で','も','と','の')
                or a['ko'].strip() not in ('이','가','은','는','을','를','도','와','과','의','에')
                or not .4*(b-y)<r-x<2*(b-y) or part not in places):continue
        above=[];right=[]
        for candidate in places:
            (l,t,u,v),j,z=candidate
            if i==j or not title(z) or len(z['ko'])<2 or '\n' in z['ko']:continue
            if abs(l-x)<.5*(b-y) and u-l>4*(r-x) and 0<=y-v<.55*(b-y):
                above.append(candidate)
            if 0<=l-r<.5*(b-y) and min(v,b)-max(t,y)>.6*(b-y):
                right.append(candidate)
        if len(above)!=1 or len(right)!=1:continue
        q,j,prev=above[0]
        (l,t,u,v),k,nxt=right[0]
        if q[3]>t or q[2]<u or prev.get('ink')!=a.get('ink'):continue
        new=(x,t,u,v)
        if any(hits(new,p) for p in guard) or any(hits(new,p) for p,h,_ in places if h not in (i,j,k)):continue
        z=dict(prev,ko=prev['ko'].rstrip()+a['ko'].strip(),single_line=True)
        try:
            fit(z,q[2]-q[0],q[3]-q[1])
            fit(nxt,u-x,v-t)
        except (ValueError,OSError):continue
        places[places.index(above[0])]=(q,j,z)
        places[places.index(right[0])]=(new,k,nxt)
        places.remove(part)
    return places
