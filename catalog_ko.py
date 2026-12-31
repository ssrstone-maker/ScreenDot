"""Interpret repeated shop labels, wrapped product titles and component diagrams.

No site dictionary.  Use the repeated title prefix as a boundary, require the
model's segmentation to cover every source word and keep the original row IDs.
"""
import json
import re
import quality

_SHOP=re.compile(r'^\s*[【\[「〈]?\s*([^】\]」〉|｜:：]{2,26}?)\s*[】\]」〉|｜:：]\s*(.{5,})$')
_TAIL=re.compile(r'(.+?)(?:\.{2,}|…+|⋯+)$')
_WEB=re.compile('購入|販売|発送|商品|価格|送料|カート|注文|通販|検索|レビュー|在庫|税込|お届け')
_JP=re.compile('[ぁ-ヺ一-鿿]')
_LATIN=re.compile(r"[a-zA-ZāēīōūĀĒĪŌŪ][a-zA-ZāēīōūĀĒĪŌŪ :,.&'()/!-]{0,85}")


def _next_line(rows,i):
    """Join a clipped continuation only when it shares the title's left edge."""
    (l,y,r,b),_,_=rows[i]
    h=b-y
    for j in range(i+1,min(len(rows),i+5)):
        (x,t,d,k),s,lang=rows[j]
        if lang!='일본어' or not -.4*h<t-b<.9*h or abs(x-l)>.8*h:continue
        if not .5*h<k-t<1.65*h or d-x>=r-l:continue
        m=_TAIL.fullmatch(s.strip())
        if m:return j,m[1]
    return None,''


def _listings(rows):
    sources={s.strip() for _,s,lang in rows if lang=='일본어'}
    web=any(_WEB.search(s) for s in sources)
    for i,(box,s,lang) in enumerate(rows):
        if lang!='일본어' or getattr(box,'subtitle',False):continue
        match=_SHOP.fullmatch(s)
        if not match:continue
        brand,title=match.groups()
        if not _JP.search(brand) or not _JP.search(title):continue
        if not (brand in sources or web and s.lstrip().startswith(('【','['))):continue
        if quality.has_latin(s):continue  # Identifier protection takes precedence.
        j,tail=_next_line(rows,i)
        if quality.has_latin(tail):j,tail=None,''
        yield i,brand,title,j,tail


def _ask(instruction,data,progress):
    import local_engine
    try:
        obj=json.loads(local_engine.chat(instruction,json.dumps(data,ensure_ascii=False),progress))
    except (json.JSONDecodeError,RuntimeError):return {}
    if not isinstance(obj,dict):return {}
    return {k:v.strip() for k,v in obj.items() if isinstance(v,str) and v.strip()}


def _parts(source,mapping):
    """The reading model may omit words or invent characters. Reject either."""
    compact=lambda s:re.sub(r'\s','',s)
    pool={compact(k):v for k,v in mapping.items() if _JP.search(k) and _LATIN.fullmatch(v)}
    remaining=compact(source)
    pairs=[]
    while remaining:
        item=max((k for k in pool if remaining.startswith(k)),key=len,default=None)
        if not item:return []
        pairs.append((item,pool[item]))
        remaining=remaining[len(item):]
    return pairs


def _pair(rows,i):
    (x,y,r,b),s,lang=rows[i]
    if len(s.strip())>3:return False
    h=b-y
    return any(j!=i and other==lang and 0<len(t.strip())<=3
               and abs(y-v)<.5*h and .66*h<d-v<1.5*h and abs(u-x)>2*h
               for j,((u,v,c,d),t,other) in enumerate(rows))


def _roman_name(term,roman,meaning):
    """Require the surname/given-name boundary in both scripts."""
    import context_ko as ko
    m=re.fullmatch(r'([一-鿿々]{1,5})([ぁ-んァ-ヺー]{2,9})',term)
    if not re.fullmatch(r'[A-Z][a-zāēīōū]+ [A-Z][a-zāēīōū]+',roman):return
    family,given=[ko._hangul_reading(w.lower()) for w in roman.split()]
    if not m:
        # Independent readings with exactly reversed names are evidence for
        # a family/given pair, even with no script change at the boundary.
        if (family and given and re.fullmatch('[一-鿿々]{3,8}',term)
                and roman.split()==meaning.split()[::-1]):
            return family,given
        return
    name=ko._kana_reading(m[2])
    if not (family and given and name):return
    if given!=name:
        if family!=name:return
        family,given=given,family
    return family,given


def _translate(rows,listing,labels,progress):
    import context_ko as ko
    i,brand,title,j,tail=listing
    source=title+tail
    query=brand+'】 '+re.sub(r'(?<=[ァ-ヿ])(?=[一-鿿]{2})',' ',source)
    if j is not None:query+=rows[j][1].strip()[len(tail):]
    reference=_ask('These are Japanese online shopping product listings including anime. Identify every store, brand, franchise, item type and character. For characters, give their canonical full name in romanization (surname first) with correct spelling from the story. Return a single JSON dictionary of original Japanese terms to English equivalents. Only include terms found verbatim in the source.',[query],progress)
    parts=_parts(source,reference)
    items=[(brand,reference.get(brand,''))]+parts
    names=[s for s,hint in items]+[rows[k][1] for k in labels]
    payload={str(n):s for n,s in enumerate(names)}
    meanings=_ask('Translate labels of a manufactured item into English according to the physical product. Translate common nouns by meaning, including traditional items and materials. Describe each component and its function clearly and concisely. Return a JSON object mapping IDs to English phrases only.',payload,progress)
    meanings={k:v for k,v in meanings.items() if k in payload and _LATIN.fullmatch(v)}
    data={}
    for key,s in payload.items():
        hint=items[int(key)][1] if int(key)<len(items) else ''
        if not _LATIN.fullmatch(hint):hint=meanings.get(key,'')
        data[key]=s+' ('+hint+')' if hint else s
    translated=_ask('일본어 쇼핑 상품명과 화면 문구를 한국어로 자연스럽게 옮겨라. 괄호의 영어는 뜻과 독음 힌트로 출력하지 마라. 판매처는 브랜드 표기, 작품명은 일본어 원제의 모든 낱말과 기호를 살려 한국어로 번역하고 인명은 본래의 성명 순서와 독음을 정확히 지켜 한글로 쓴다. 상품 종류, 재료 및 구성품과 상품 앞뒷면 표기는 한자음이나 일본식 발음 대신 실물을 설명하는 한국어 명사로 옮긴다. 결과는 입력과 동일한 번호를 키로 한국어 문자열만 값으로 한 JSON 객체.',data,progress)
    result={}
    for k in list(translated):
        t=translated[k]
        if k not in payload or not ko._checked(t,payload[k]) or quality.has_latin(t):
            del translated[k]
    # Separate the physical name of a short item from its pronunciation.
    # A brand or character name should not become a literal translation.
    components={str(n):meanings[str(n)] for n,(s,roman) in enumerate(items)
                if n and roman!=meanings.get(str(n)) and len(s)<=6
                and re.search('[ぁ-ん]',s) and re.search('[一-鿿]',s)
                and re.fullmatch('[A-Za-z]+',meanings.get(str(n),''))}
    brief={str(k):rows[i][1] for k,i in enumerate(labels) if len(rows[i][1])<=3}
    if brief:
        # A product title can bias the reading of one-character labels.
        gloss=_ask('These are labels and UI controls in a product image. Translate each phrase into English according to its intended meaning. Distinguish physical parts, sides and materials of a product. Return only a JSON object mapping each ID to an English string.',brief,progress)
        for k,v in gloss.items():
            if k in brief and _LATIN.fullmatch(v):components[str(int(k)+len(items))]=v
    if components:
        short=_ask('이 물품과 삽입물, 포장, 각각의 부품은 한국어로 뭐라고 부르나요? 영어 품목명 중 직역이 부자연스러운 말이 있습니다. 한국 매장에서 실제 쓰는 이름을 한 단어로만 대답해주세요. 동일한 번호의 한국어 단어만 JSON 객체로 출력합니다.',components,progress)
        for key,v in short.items():
            if key in components and re.fullmatch('[가-힣]{1,6}',v) and ko._checked(v,payload[key]):
                translated[key]=v
    for n,k in enumerate(labels,len(items)):
        if str(n) in translated:result[k]=translated[str(n)]
    store=translated.get('0')
    if not store and re.fullmatch('[一-鿿々]{2,10}',brand):
        roman=reference.get(brand,'').lower().replace('-','')
        if re.fullmatch('[a-zāēīōū]{3,24}',roman):store=ko._hangul_reading(roman)
    if not store:return result
    for k,(_,s,lang) in enumerate(rows):
        if lang=='일본어' and s.strip()==brand:result[k]=store
    if not parts:return result
    primary=[]
    continuation=[]
    boundary=len(re.sub(r'\s','',title))
    cursor=0
    for n,(term,roman) in enumerate(parts,1):
        key=str(n)
        t=translated.get(key)
        proper=_roman_name(term,roman,meanings.get(key,''))
        if proper:t=' '.join(proper)
        if not t:return result
        if cursor<boundary<cursor+len(term):
            if not proper or term[boundary-cursor:]!=tail:return result
            primary.append(proper[0])
            continuation.append(proper[1])
        else:
            (primary if cursor<boundary else continuation).append(t)
        cursor+=len(term)
    t='['+store+'] '+' '.join(primary)
    if not ko._checked(t,rows[i][1]):return result
    if j is not None:
        u=' '.join(continuation)+'…'
        if not ko._checked(u,rows[j][1]):return result
        result[j]=u
    result[i]=t
    return result


def _diagram_labels(rows,progress,terms):
    """Group matching labels on opposite sides of an illustration.

    All distances use local label height and pair separation.  When a central
    caption has comparable scale, include it without taking nearby prose or
    unrelated columns. Allow the same label when the surface pass has
    recognized a solid backing.
    """
    candidates=[]
    for i,(box,s,lang) in enumerate(rows):
        if type(box)!=tuple and not getattr(box,'solid_label',False):continue
        if lang!='일본어' or not re.fullmatch('[一-鿿]{1,2}',s):continue
        if quality.custom(s,terms):continue
        x,y,r,b=box
        h=b-y
        if h<=0 or not .45*h<=(r-x)/len(s)<=1.65*h:continue
        candidates.append((i,(x+r)/2,(y+b)/2,h))
    ids=set()
    for n,(i,x,y,h) in enumerate(candidates):
        for j,u,v,g in candidates[n+1:]:
            if rows[i][1]==rows[j][1] or len(rows[i][1])!=len(rows[j][1]):continue
            if min(h,g)<.72*max(h,g) or abs(y-v)>.43*max(h,g):continue
            span=abs(x-u)
            if span<4*max(h,g):continue
            ids.update((i,j))
            for k,a,b,c in candidates:
                if abs(a-(x+u)/2)>.2*span or not .65*h<c<1.6*h:continue
                if 1.1*h<abs(b-y)<1.7*span:ids.add(k)
    if not ids or len(ids)>16:return {}
    progress('나란히 표시된 짧은 라벨과 부품 명칭 확인 중…')
    # Keep neighbouring inscriptions in context even when no shop title
    # remains in a cropped capture. Protected identifiers stay in their path.
    include=set(ids)
    if len(rows)<=16:
        include.update(i for i,(box,s,lang) in enumerate(rows)
                       if lang=='일본어' and 3<=len(s)<=36 and not quality.has_latin(s)
                       and _JP.search(s) and not quality.custom(s,terms)
                       and not getattr(box,'subtitle',False) and not getattr(box,'caption',False))
    # Position paired captions next to each other in the model input.
    # A vertical inscription can start between their baselines, so OCR
    # index alone is not a reliable way to express adjacency.
    order=sorted(include,key=lambda i:(i not in ids,i))
    data={str(n):rows[i][1] for n,i in enumerate(order)}
    hints=_ask('These are labels and UI controls in a product image. Translate each phrase into English according to its intended meaning. Distinguish physical parts, sides and materials of a product. Return only a JSON object mapping each ID to an English string.',data,progress)
    hints={k:v for k,v in hints.items() if k in data and _LATIN.fullmatch(v)}
    brief={k:v for k,v in hints.items() if order[int(k)] in ids}
    if len(brief)<2:return {}
    words=_ask('이 물품과 삽입물, 포장, 각각의 부품은 한국어로 뭐라고 부르나요? 영어 품목명 중 직역이 부자연스러운 말이 있습니다. 한국 매장에서 실제 쓰는 이름을 한 단어로만 대답해주세요. 동일한 번호의 한국어 단어만 JSON 객체로 출력합니다.',brief,progress)
    result={order[int(k)]:v for k,v in words.items() if k in brief and re.fullmatch('[가-힣]{1,6}',v)
            and quality.valid(data[k],v)}
    if len(set(result.values()))<2:return {}
    if include!=ids:
        annotated={k:v+' ('+hints[k]+')' if k in hints else v for k,v in data.items()}
        other=_ask('일본어 쇼핑 상품명과 화면 문구를 한국어로 자연스럽게 옮겨라. 괄호의 영어는 뜻과 독음 힌트로 출력하지 마라. 판매처는 브랜드 표기, 작품명은 일본어 원제의 모든 낱말과 기호를 살려 한국어로 번역하고 인명은 본래의 성명 순서와 독음을 정확히 지켜 한글로 쓴다. 상품 종류, 재료 및 구성품과 상품 앞뒷면 표기는 한자음이나 일본식 발음 대신 실물을 설명하는 한국어 명사로 옮긴다. 결과는 입력과 동일한 번호를 키로 한국어 문자열만 값으로 한 JSON 객체.',annotated,progress)
        for k,v in other.items():
            if k in data and quality.valid(data[k],v) and not quality.has_latin(v):
                result.setdefault(order[int(k)],v)
    return result


def resolve(rows,progress,terms):
    """Return only rows whose entire source was accounted for, by original ID."""
    listings=list(_listings(rows))
    if not listings:return _diagram_labels(rows,progress,terms)
    result={}
    used={i for i,_,_,j,_ in listings}|{j for _,_,_,j,_ in listings}
    brands={brand for _,brand,_,_,_ in listings}
    labels=[k for k,(box,s,lang) in enumerate(rows)
            if lang=='일본어' and k not in used and s not in brands and len(s)<=32
            and not quality.has_latin(s) and _JP.search(s) and not quality.custom(s,terms)
            and (len(s)>1 or _pair(rows,k)) and not getattr(box,'subtitle',False)]
    for listing in listings[:6]:
        i,brand,title,j,tail=listing
        if quality.custom(brand+title+tail,terms):continue
        progress('상품명과 구성품 표기를 문맥에 맞춰 대조하는 중…')
        result.update(_translate(rows,listing,labels[:16],progress))
        labels=[]
    return result
