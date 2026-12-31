"""Read aligned Japanese dialogue in context, retaining the original line boxes."""
from difflib import SequenceMatcher
import json,re
import numpy as np
from PIL import ImageOps
import text_regions as tx
import quality

class Subtitle(tuple):
    subtitle=True

def _candidate(row):
    box,s,lang=row
    l,t,r,b=box
    return (lang=='일본어' and not getattr(box,'caption',False)
            and (type(box)==tuple or getattr(box,'solid_label',False) or getattr(box,'event_line',False))
            and r-l>=2.4*(b-t) and 4<=len(s)<=100 and re.search('[ぁ-ヺ一-鿿]',s)
            and not quality.important(s))

def _adjacent(first,next_box):
    x,y,r,b=first
    l,t,u,d=next_box
    h=max(b-y,d-t)
    return (min(b-y,d-t)>=.69*h and -.12*h<=t-b<=1.05*h and
            min(abs(l-x),abs(r-u),abs(l+u-x-r)/2)<.76*h)

def _plain(s):
    return re.sub(r'[\s。!！、…,.?？「」]','',quality.norm(s))

def _spacing_vote(raw,old,new):
    """In full-width type, predicted character gaps should cut little ink."""
    import poster_lines
    if len(new)<6 or len(old)!=len(new)+1 or not re.fullmatch('[ぁ-ヿ一-鿿]+',new):return False
    info=poster_lines.measure(raw)
    if not info:return False
    ink,(x,y,w,h),_=info
    if not .78<=w/(len(new)*h)<=1.42:return False
    projection=ink[:,x:x+w].sum(0)/h
    def cost(n):
        return np.interp(np.arange(1,n)*w/n,np.arange(w),projection).mean()
    return cost(len(new))<.15 and cost(len(new))+.075<cost(len(old))

def _read(pic,group,progress):
    import local_engine,ink_lines,vision
    if not getattr(progress,'precise',False) or not local_engine.pen_available():return
    trusted=set()
    for i,(box,source,_) in enumerate(group):
        raw=np.asarray(pic.crop(box))
        original,confidence=vision.read(raw,'japan')
        if confidence>=.98 and quality.norm(source)==quality.norm(original):
            trusted.add(i)
    if len(trusted)==len(group):return
    patch=pic.crop(tx.bounds([b for b,_,_ in group]))
    progress('내 PC에서 대사 원문 다시 확인 중…')
    try:
        words=ink_lines._visual(patch,progress)
        if len(words)!=len(group):return
        for i,(box,source,_) in enumerate(group):
            if i in trusted:continue
            word=words[i]
            old,new=_plain(source),_plain(word)
            if not new or quality.important(source)!=quality.important(word):continue
            if not re.search('[ぁ-ヺ一-鿿]',word) or not .60*len(old)<=len(new)<=1.5*len(old):continue
            if SequenceMatcher(None,old,new).ratio()<.40:continue
            if quality.numbers(source)!=quality.numbers(word):
                # Protect counters, currency, times, etc. A spurious isolated
                # digit can be removed only after independent re-reading.
                if re.search(r'\d(?:[年月日時分秒回人個枚本点円%％万章話階号]|[.:/]\d)|\d{2,}',quality.norm(source)):continue
                tile=pic.crop(box)
                other=ink_lines._visual(ImageOps.autocontrast(tile),progress)
                if len(other)!=1 or _plain(other[0])!=new:continue
                raw=np.asarray(tile)
                if not _spacing_vote(raw,old,new) and not any(
                        quality.numbers(vision.read(np.clip((raw.astype(float)-p)*3+128,0,255).astype('uint8'),'japan')[0])==
                        quality.numbers(word) for p in (80,120,160,195)):continue
            group[i][1]=word.strip()
    except RuntimeError:
        # A missing or unavailable visual model does not invalidate ordinary OCR.
        return

def review(pic,rows,progress):
    import poster_lines
    result=[list(row) for row in rows]
    candidates=sorted((i for i,row in enumerate(result) if _candidate(row)),key=lambda i:result[i][0][1])
    # A grid of short printed labels is strong evidence for a poster.
    # Keep its accompanying promotional copy in the same translation batch.
    headers=[b for b,s,_ in result if getattr(b,'event_line',False) and len(s)<=8]
    if any(sum(abs(y+t-d-v)<.5*(t-y) for (_,v,_,d) in headers)>=3
           for (_,y,_,t) in headers):return rows
    processed=set()
    for i in candidates:
        if i in processed:continue
        ids=[i]
        for j in candidates:
            if len(ids)>=5:break
            if j not in processed and j not in ids and _adjacent(result[ids[-1]][0],result[j][0]):
                left,top,right,bottom=result[ids[-1]][0]
                x,y,r,d=result[j][0]
                common=min(r,right)-max(x,left)
                # A third baseline between these rows breaks the sentence
                # even when the outer rows happen to share a right margin.
                if common>0 and any(
                    (top+bottom)<t+v<(y+d) and
                    min(r,right,u)-max(x,left,l)>.45*common
                    for k,((l,t,u,v),_,_) in enumerate(result) if k not in ids and k!=j):
                    continue
                ids.append(j)
        group=[result[j] for j in ids]
        text=''.join(s for _,s,_ in group)
        if not re.search('[ぁ-ん]{2}',text):continue
        if not (re.search(r'[。！？!?…」]|(?:です|ます|だよ|じゃん|だね|だな|かな|よね|だろ|かい)$',text)
                or (len(ids)>1 and re.search('[をにがてはでと、]$',group[0][1]))):continue
        if len(ids)==1 and (len(text)<8 or not re.search('[。！？!?…」]$',text)):continue
        if len(ids)==1 and getattr(group[0][0],'event_line',False) and any(getattr(b,'event_line',False) for k,(b,_,_) in enumerate(result) if k!=i):continue
        processed.update(ids)
        if len(processed)>28:break
        _read(pic,group,progress)
        key=tx.bounds([b for b,_,_ in group])
        densities=[]
        for n,row in enumerate(group):
            b=Subtitle(row[0])
            b.group=key
            b.notice=bool(re.match(r'^\s*[※●◆■○▶＊•]',row[1]))
            b.index=n
            b.count=len(ids)
            b.alignment='center'
            if len(group)>1:
                b.alignment=min(('left','center','right'),key=lambda name:np.ptp([
                    {'left':x,'center':(x+r)/2,'right':r}[name] for (x,_,r,_),_,_ in group]))
            info=poster_lines.measure(np.asarray(pic.crop(b)))
            b.printed=info is not None
            if info:
                ink,(_,_,w,h),_=info
                densities.append(ink.sum()/max(1,w*h))
            row[0]=b
        if any(b.notice and not b.printed for b,_,_ in group):
            import lettering
            styles=[]
            for b,_,_ in group:
                tile=np.asarray(pic.crop(b))
                delta=tx.distance(tile,tx.backdrop(tile))
                core=(delta>max(22,np.percentile(delta,97)*.52)).astype('uint8')
                if core.any():styles.append(lettering.features(core))
            if styles:
                thick,_,contrast,_=np.median(styles,axis=0)
                for b,_,_ in group:b.serif=thick<.095 and contrast>1.12
        if densities:
            weight=int(np.interp(np.median(densities),[.10,.23,.4],[340,480,730]))
            for b,_,_ in group:b.weight=weight
    return result

def _reflow(rows,text):
    """Wrap a single translated sentence at Korean word boundaries.
    A number must stay on the same source line. Otherwise request line IDs.
    """
    if not isinstance(text,str) or re.search('[ぁ-ヿ一-鿿]',text):return
    text=re.sub(r'(\d)\s+(분|시|월|일|초|원|개|회|명|장|번)(?![가-힣]{3})',r'\1\2',text)
    words=text.split()
    if not len(rows)<=len(words)<=96:return
    widths=[b[2]-b[0] for b,_,_ in rows]
    states={0:(0.,[])}
    for i,(_,source,_) in enumerate(rows):
        want=len(text)*widths[i]/sum(widths)
        choices={}
        for j,(score,prev) in states.items():
            ends=[len(words)] if i==len(rows)-1 else range(j+1,len(words)-len(rows)+i+2)
            for e in ends:
                line=' '.join(words[j:e])
                if not quality.valid(source,line):continue
                cost=score+((len(line)-want)/max(1,want))**2
                if re.search(r'(?:건|건데|것은|하면|니까|지만|는데|고|서|,|!|\?)$',line):cost-=.06
                if e not in choices or cost<choices[e][0]:choices[e]=cost,prev+[line]
        states=choices
    if len(words) in states:return states[len(words)][1]

def translate(rows,progress,extra):
    import local_engine
    system='일본어 게임 대사를 한국어로 자연스럽게 번역하라. 이어지는 줄은 문맥에 맞게 번역하되 각 줄의 내용은 해당 번호에 남겨 둔다. 말투와 반말, 존댓말, 문장부호를 보존한다. 일본어가 남지 않게 한다. 결과는 각 키에 해당하는 한국어 문자열을 넣은 JSON 객체만 반환한다. 예시 {"0":"첫 줄","1":"다음 줄"}'
    notice=any(re.match(r'^\s*[※●◆■○▶＊•]',s) for _,s,_ in rows)
    if notice:
        system='각 안내 사항을 자연스럽고 간결한 한국어로 완역하라. 번호별 독립 문장이다. 한자와 가나는 남기지 않는다. 주의 기호와 모든 수량, 인원, 횟수, 조건을 보존한다. 숫자는 아라비아 숫자로 쓰고 단위를 붙인다. 공지문에는 정중한 문체를 쓴다. JSON 객체로 키와 한국어 문자열만 응답한다.'
        terms=quality.vocab(' '.join(t for _,t,_ in rows),{
            '予約':'예약','抽選':'추첨','配布':'배포','特典':'특전','鑑賞':'관람','来場者':'관람객',
            '在庫':'재고','入場':'입장','参加費':'참가비','送料':'배송비','割引':'할인','購入':'구매',
            '応募':'응모','景品':'경품','返品':'반품','交換':'교환','擦れ':'마모','不良品':'불량품',
            'プレゼント':'증정','なくなる':'소진되다','入荷':'입고','再販':'재판매','招待':'초대'})
        system+=' 요약하지 않는다. 특히 열거한 항목과 형용사, 예외, 제한 사항을 하나도 생략하지 않는다. 물품 수량은 개로 표기한다. 재고가 떨어질 때는 소진으로 표현한다. 짧은 문구는 명사형으로 간결하게 유지한다.'
        if terms:system+=' 용어집 '+json.dumps(terms,ensure_ascii=False)
        system+=' Use every adjective and adverb, especially degrees of severity. Treat item counters as 개 for physical objects. Avoid literal Japanese grammar.'
    if extra:system+='\n사용자 사전 '+json.dumps(extra,ensure_ascii=False)
    def ask(data):
        try:
            obj=json.loads(local_engine.chat(system,json.dumps(data,ensure_ascii=False),progress))
            return obj if isinstance(obj,dict) else {}
        except json.JSONDecodeError:return {}
    joined=''.join(s for _,s,_ in rows)
    # UI instructions often omit punctuation. Reflowing complete sentences
    # by width can move a modifier (even a negation) onto the wrong line.
    closed=r'(?:[。！？!?」』]|です|ます|でした|ました|ません|ください|だよ|だね|だろ|じゃん|だな|よね|でしょう|ましょう)$'
    if (not notice and len(rows)>1 and len(rows)==rows[0][0].count and
        not any(re.search(closed,s.strip()) for _,s,_ in rows[:-1])):
        whole=ask({'0':joined}).get('0')
        if (quality.valid(joined,whole) and re.search('[가-힣]',whole)
                and not re.search(r'[가-힣][.!?。！？]\s*[가-힣0-9]',whole)):
            lines=_reflow(rows,whole)
            if lines:return lines
    res=ask({str(i):quality.notice_source(s) if notice else s for i,(_,s,_) in enumerate(rows)})
    return [res.get(str(i)) for i in range(len(rows))]
