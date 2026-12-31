"""In-memory lineage for a single capture. Never persisted by the UI."""
from contextvars import ContextVar
import re
from difflib import SequenceMatcher
import numpy as np
from page_evidence import key
from text_regions import covered

_current=ContextVar('page_candidates',default=None)
JP=re.compile('[ぁ-ヺ一-鿿]')
def start(pic):
    data={'candidates':[],'rows':[],'review':[],'events':[]}
    return data,_current.set((pic,data,{}))
def close(token):
    cur=_current.get()
    if cur:
        for v in cur[1]['candidates']:
            if v['state']=='open':v.update(state='error',reason='작업이 완료되지 않음')
    _current.reset(token)
def event(action,**details):
    cur=_current.get()
    if cur:cur[1]['events'].append(dict(action=action,**details))
def add(stage,box,text='',score=None,pic=None,reason=None):
    cur=_current.get()
    if not cur:return
    if pic is not None and pic is not cur[0]:
        stage='tile/'+stage
    data,seen=cur[1:]
    rect=tuple(map(int,box)) if box is not None else None
    if rect and (rect[2]<=rect[0] or rect[3]<=rect[1]):return
    ident=(rect,text,stage.startswith('tile/'))
    if ident in seen:
        v=seen[ident]
        if stage not in v['stages']:v['stages'].append(stage)
    else:
        v=dict(id=len(seen)+1,box=rect,source=str(text),stages=[stage],state='open')
        seen[ident]=v
        data['candidates'].append(v)
    if score is not None:v['confidence']=round(float(score),4)
    if reason:v['decision']=reason
    return v
def rows(stage,items,pic=None):
    if _current.get():
        for b,s,_ in items or ():add(stage,b,s,pic=pic)
def relation(a,b):
    return max(covered(a,b),covered(b,a))
def finish(items,tr,active,fallback,pic,image,mode):
    cur=_current.get()
    if not cur:return
    import row_delivery
    data=cur[1]
    retry={ev['index'] for ev in data['events'] if ev['action']=='placement_retry_review'}
    if retry:
        data['placement_review']=sorted(retry.union(data.get('placement_review',())))
    records=data['rows']
    base=np.asarray(pic.convert('RGB'))
    result=np.asarray(image.convert('RGB'))
    for i,((b,s,l),t) in enumerate(zip(items,tr)):
        x,y,r,d=map(int,b)
        if i not in active:state='excluded'
        elif not t or isinstance(t,row_delivery.Pending) or (JP.search(s) and t==s):state='review'
        elif i in fallback or (mode==1 and getattr(b,'caption',False)):state='footer'
        elif i in data.get('placement_review',()) or hasattr(b,'narrow_stock'):state='review'
        elif base.shape==result.shape and not np.any(abs(base[y:d,x:r].astype(np.int16)-result[y:d,x:r])>12):state='unchanged'
        else:state='painted'
        records.append(dict(index=i,box=tuple(map(int,b)),state=state,source=s,target=t,parents=[]))
    rows('final',items)
    norm=[key(v['source']) for v in records]
    symbols=[ev['box'] for ev in data['events'] if ev['action']=='protected_symbols']
    for v in data['candidates']:
        s=v['source'];a=v['box'];k=key(s)
        if v['stages'][0].startswith('tile/'):
            v.update(state='tile',reason='타일 내부 기록 · 페이지 좌표는 결합 후 별도 추적')
            continue
        if a and symbols and re.fullmatch('[メ乂又×Xx✕✖〆]{2,12}',s) and any(covered(a,p)>.43 and covered(p,a)>.60 for p in symbols):
            v.update(state='protected',reason='반복 기호 모양 확인')
            continue
        hits=[j for j,r in enumerate(records) if a and relation(a,r['box'])>.28]
        if not s:
            v.update(state='region' if hits else 'unmatched',reason='검출 영역만 있음',links=hits)
            continue
        if not a:
            v.update(state='evidence',reason='좌표 없는 보조 판독')
            continue
        matched=[j for j in hits if k and norm[j] and (k in norm[j] or (len(k)>=4 and SequenceMatcher(None,k,norm[j]).ratio()>.82))]
        if not matched and len(hits)>1 and k:
            # Require actual sub-strings covering the entire parent, not just a nearby box.
            split=[j for j in hits if norm[j] and norm[j] in k]
            leftover=k
            for j in sorted(split,key=lambda j:-len(norm[j])):leftover=leftover.replace(norm[j],'',1)
            if not leftover:matched=split
        if matched:
            if any(k==norm[j] for j in matched):
                matched=[max((j for j in matched if k==norm[j]),key=lambda j:covered(a,records[j]['box'])+covered(records[j]['box'],a))]
            v.update(links=matched,state='linked',reason='행 연결' if len(matched)==1 else '분할')
            for j in matched:records[j]['parents'].append(v['id'])
            continue
        if not JP.search(s):
            v.update(state='protected',reason='일본어 이외의 후보')
            continue
        v.update(state='review',reason=v.get('decision') or ('영역 내 판독 불일치' if hits else '대응 번역 행 없음'))
        if len(k)>=2 and ({'layout','ground','block','page','reread','credit_retry','parallel_read'}.intersection(v['stages']) or v.get('confidence',0)>.88):
            if not any(norm[j] and k in norm[j] for j in hits):
                data['review'].append(v['id'])


    # A whole phrase may have been assigned to a rectangle covering its first
    # line only. Never count the adjacent row as replaced on the strength of
    # that partial change when a second grounded band still has original ink.
    if mode==0 and base.shape==result.shape:
        from delivery_checks import residual
        missing=[]
        for v in data['candidates']:
            a=v['box']
            if not a or 'ground' not in v['stages'] or v['state']!='review':continue
            k=key(v['source'])
            if len(k)<3 or not JP.search(k) or not any('layout' in z['stages'] and z['box']
                    and key(z['source'])==k and covered(a,z['box'])>.58 for z in data['candidates']):continue
            if any(covered(a,r['box'])>.5 or covered(r['box'],a)>.6 for r in records):continue
            x,y,u,h=map(int,a)
            if min(x,y)<0 or u>pic.width or h>pic.height or min(u-x,h-y)<8:continue
            if residual(base[y:h,x:u],result[y:h,x:u])<.55:continue
            missing.append(v['id'])
            for r in records:
                if r['state']=='painted' and covered(a,r['box'])>.12:
                    r['state']='review'
        data['unassigned']=missing
    # Preserve the displaced observation, including why and where it was merged.
    for ev in data['events']:
        if ev['action']!='evidence_final' or ev.get('method')!='duplicate':continue
        i,j=ev['index'],ev['linked']
        if records[j]['state']=='painted' and norm[i]==norm[j]:
            records[i].update(state='merged',representative=j)

