"""Source-preserving checks shared by offline and opt-in external translation."""
import re
import unicodedata
from contextvars import ContextVar

# Per worker, never persist image text in a global cache.
drafts=ContextVar('translation_drafts',default=None)

PROTECTED=re.compile(r'https?://[^\s가-힣ぁ-ヿ一-鿿<>]+|[A-Za-z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}|(?<![a-zA-Z0-9])(?=[a-zA-Z0-9_-]*\d)[a-zA-Z]+[-_]?\d[a-zA-Z0-9_-]*')
def norm(s):
    text=unicodedata.normalize('NFKC',s)
    # Some dingbat numbers have a digit value but no compatibility mapping.
    return re.sub('[❶-❿⓫-⓴⓵-⓾➀-➓]',lambda m:str(int(unicodedata.numeric(m[0]))),text)

LATIN=re.compile(r"[A-Za-z0-9Ａ-Ｚａ-ｚ０-９À-ÖØ-öø-ɏ]+(?:[._+'-][A-Za-z0-9Ａ-Ｚａ-ｚ０-９À-ÖØ-öø-ɏ]+)*")
def has_latin(s):
    return bool(re.search('[A-Za-zÀ-ÖØ-öø-ɏ]',norm(s)))
def literals(s):
    return [m[0] for m in LATIN.finditer(s) if has_latin(m[0])]

def same_mixed_line(first,second,confirmed=False):
    from difflib import SequenceMatcher
    def canonical(s):
        s=re.sub(r'\s+','',norm(s))
        return LATIN.sub(lambda m:m[0].lower().translate(str.maketrans('01','ol'))
                         if re.search('[a-zA-Z]',m[0]) else m[0],s)
    a,b=canonical(first),canonical(second)
    # Only permit a digit/letter correction inside a predominantly alphabetic
    # word. Product numbers, separate dates and URLs must remain exact.
    if not re.search('[ぁ-ヺ一-鿿]',b) or not literals(second):return False
    if re.search('://|@',first):return False
    if re.findall(r'\d+',a)!=re.findall(r'\d+',b):return False
    if literals(a)!=literals(b):
        if not confirmed or len(literals(a))!=len(literals(b)):return False
        if any(SequenceMatcher(None,x,y).ratio()<.72 for x,y in zip(literals(a),literals(b))):return False
    for x,y in zip(literals(first),literals(second)):
        if x==y:continue
        if re.search(r'\d',y) or (re.search(r'\d',x) and not re.fullmatch('[A-Za-z]{2,}[01][A-Za-z]+',x)):return False
    return SequenceMatcher(None,a,b).ratio()>=.88

def important(t):
    return [s.rstrip('.,!?)') for s in PROTECTED.findall(norm(t))]

# Match address components only at a counter boundary. A bare 番 may
# instead be part of a word (一番好き), and is not a safe number anchor.
_ADDRESS_UNIT=r'(?:丁目|番地|地割|番(?=\s*(?:の\s*)?[\d一二三四五六七八九十〇零]+号))'
_NUMBERED_UNIT=re.compile(r'(?<![一二三四五六七八九十百千万億兆])[一二三四五六七八九十〇零]+(?=\s*(?:'+_ADDRESS_UNIT+r'|周年|号室))')

def decimal_text(s):
    digits='〇一二三四五六七八九'
    def to_decimal(m):
        t=m[0].replace('零','〇')
        if '十' in t:
            a,b=t.split('十',1)
            if len(a)>1 or len(b)>1 or '十' in b:return t
            return str((digits.index(a) if a else 1)*10+(digits.index(b) if b else 0))
        return ''.join(str(digits.index(c)) for c in t)
    # A numbered title need not have a counter after its ordinal. Never
    # convert a prefix of a longer numeral that this parser cannot handle.
    text=re.sub(r'(?<=第)[一二三四五六七八九十〇零]+(?![一二三四五六七八九十〇零百千万億兆])',to_decimal,norm(s))
    text=_NUMBERED_UNIT.sub(to_decimal,text)
    # Four-digit imprints sometimes omit 年. Avoid shorter name fragments.
    prefix=r'(?<![零〇一二三四五六七八九十百千万億兆])'
    text=re.sub(prefix+r'(?:一九|二[〇零])[零〇一二三四五六七八九]{2}(?![零〇一二三四五六七八九十百千万億兆])',to_decimal,text)
    def hundreds(m):
        h,t,u=m.groups()
        return str((digits.index(h) if h else 1)*100
                   +(0 if t is None else 10*(digits.index(t) if t else 1))
                   +(digits.index(u) if u else 0))
    text=re.sub(prefix+r'([一二三四五六七八九]?)百(?:([一二三四五六七八九]?)十)?([一二三四五六七八九]?)(?=年|周年)',hundreds,text)
    return re.sub(r'[一二三四五六七八九十〇零]+(?=[年月日時分秒点歳巻回階号]|(?:人|名|枚|個|冊|本|台|組)(?![気前物部体公社]))',to_decimal,text)

_NATIVE={'한':1,'두':2,'세':3,'네':4,'다섯':5,'여섯':6,'일곱':7,'여덟':8,'아홉':9,'열':10}
_COUNT=re.compile(r'(?<![가-힣])('+'|'.join(_NATIVE)+r')\s*(?=사람|명|개|회|점|장|번|권|대|세트|시간|분|초|층|마리|살|팀|부|잔|병|곳|쌍)')
def numbers(s):
    t=_COUNT.sub(lambda m:str(_NATIVE[m[1]]),decimal_text(s))
    return re.findall(r'\d+',t)

def notice_source(source):
    """Disambiguate item counters from points only in merchandise contexts."""
    s=decimal_text(source)
    if (re.search(r'商品|グッズ|プレゼント|景品|購入|注文|配布|品物|特典|お買い上げ',s)
            and not re.search(r'得点|点数|満点|スコア|ポイント|点以上|点以下',s)):
        s=re.sub(r'(?<=\d)点(?!数|満点|目)', '개',s)
    return s

def clean(source,text):
    if not isinstance(text,str):return text
    if '丁目' in source:text=re.sub(r'(?<=\d)\s+(?=[초쵸]메)','',text)
    if re.search(r'\d',norm(source)) and re.search('[가-힣]',text):
        text=re.sub(r'(\d)\s+(년|월|일|회|명|개|장|점|인|분|시|초|권|번|층|원|부)(?=$|[\W\d]|당|씩|[을를은는의에으이가도만와과])',r'\1\2',text)
        text=re.sub(r'(\d일)\s*\(\s*([월화수목금토일])\s*\)',r'\1(\2)',text)
    text=re.sub(r'(\d)\s+(년|월|일|시|분)(?=부터|까지|이후|차)',r'\1\2',text)
    text=re.sub(r'(\d)\s+(일|시|분|초|개|명|층|월|년)(?=입니다|이며|이고|이라|이에요|까지|부터)',r'\1\2',text)
    text=re.sub(r'(?<=\d)\s*×\s*(?=\d)','×',text)
    if has_latin(source) and needs_korean(source):
        text=re.sub(r'(?<=[A-Za-z]) +(의|로|을|를|와|과|이나|나|이|가|에서)(?=\s|[.!?,]|$)',r'\1',text)
    # Keep the start/end meaning of calendar ranges. Require the same date
    # in both strings, and do not insert a second particle or range sign.
    for m in re.finditer(r'(?:(\d{1,2})月)?(\d{1,2})日(?:\([月火水木金土日]\))?(より|から|まで)',norm(source)):
        anchor=(m[1]+r'월\s*' if m[1] else '')+m[2]+r'일(?:\([월화수목금토일]\))?'
        mark='까지' if m[3]=='まで' else '부터'
        text=re.sub(r'(?<!\d)('+anchor+r')(?=\s|$)(?!\s*(?:부터|까지|이후|시작|[~∼〜-]))',
                    lambda v:v[1]+mark,text,count=1)
    if text.strip() and len(source.strip())>=3:
        for left,right in ('《》','〈〉','【】','「」','『』','（）','()'):
            if source.strip().startswith(left) and source.strip().endswith(right):
                if text.strip()[0] not in '《〈【「『（([<“"' and text.strip()[-1] not in '》〉】」』）)]>”"':
                    text=left+text.strip()+right
                break
    if source.lstrip().startswith('※') and text.strip():
        text='※ '+text.strip().lstrip('※ ').strip()
        if source.rstrip().endswith('※'):text=text.rstrip('※ ')+' ※'
    return text

def needs_korean(source):
    return bool(re.search('[ぁ-ヺ一-鿿]',norm(source)))

def incomplete(source,target):
    if not isinstance(target,str) or not target.strip():return True
    if needs_korean(source):
        return bool(re.search('[ぁ-ヺ一-鿿]',norm(target)) or not re.search('[가-힣ㄱ-ㅎㅏ-ㅣ]',target))
    return False

def tone_warning(source,target):
    s=re.sub('[。！!？?…〜～~」』 ]+$','',source)
    if not re.search('[ぁ-ん]',s) or not target:return False
    polite=bool(re.search(r'(?:ます|ません|ました|でしょう|です|ください)(?:か|ね|よ|よね)?$',s))
    plain=bool(re.search(r'(?:たい|だろ|だよ|だぞ|ろよ|だな|じゃん|なの|だね)$',s))
    ko=re.sub('[.?!…。」~ ]+$','',target)
    formal=bool(re.search('(요|니다|니까|세요|십시오)$',ko))
    return (plain and formal) or (polite and not formal and bool(re.search('(어|야|해|지|줘|네|아|거든|자)$',ko)))

def _count_values(s):
    """Compare common large counters without allowing dropped magnitudes."""
    s=norm(s)
    def expand(m):
        raw=m[1].replace(',','')
        if not raw.isdecimal():raw=str('一二三四五六七八九'.index(raw)+1)
        return str(int(raw)*{'百':100,'千':1000,'万':10000,'백':100,'천':1000,'만':10000}.get(m[2],1))
    s=re.sub(r'(?<![\d.,一二三四五六七八九十百千万])(\d{1,3}(?:,\d{3})+|\d+|[一二三四五六七八九])([百千万백천만]?)(?=\s*[人名個枚本円명개장권원])',expand,s)
    return numbers(s)

def remember(source,target):
    bucket=drafts.get()
    if bucket is not None and isinstance(target,str) and re.search('[가-힣]',target):
        candidates=bucket.setdefault(source,[])
        if target not in candidates:candidates.append(target)

def valid(source,target):
    remember(source,target)
    if not isinstance(target,str) or not target.strip() or re.search('�|⁇',target):return False
    if incomplete(source,target):return False
    raw=re.findall(r'\d+',norm(source))
    # Do not let a lost counter pass because the remaining Arabic digits match.
    if (raw!=re.findall(r'\d+',norm(target)) or _NUMBERED_UNIT.search(norm(source))
            or (raw and re.search(r'[一二三四五六七八九十](?:人様|名様|[枚個冊回点])',source))):
        # A spelled-out ordinal can legitimately become a Korean numbered
        # stage. Require the counter and preserve all other digits in order.
        counted=source
        if re.search(r'(?<![一二三四五六七八九十百千万])[一二三四五六七八九]次',source) and re.search(r'\d',norm(target)):
            counted=re.sub(r'(?<![一二三四五六七八九十百千万])([一二三四五六七八九])次',
                           lambda m:str('〇一二三四五六七八九'.index(m[1]))+'次',norm(source))
            if re.findall(r'(\d+)次',counted)!=re.findall(r'(\d+)\s*차',norm(target)):return False
        if numbers(counted)!=numbers(target):
            if not re.search('[一二三四五六七八九0-9][百千万][人名個枚本円]',norm(source)):return False
            if _count_values(source)!=_count_values(target):return False
    if important(source)!=important(target):return False
    if re.search(r'(.{3,})[,，]\s*\1$',target) and not re.search(r'(.{3,})\1',source):return False
    return True

def vocab(text,terms):
    return {k:v for k,v in terms.items() if k in text and
            (not re.fullmatch('[ァ-ヺー]+',k) or
             re.search('(?<![ァ-ヺー])'+re.escape(k)+'(?![ァ-ヺー])',text))}

def custom(text,terms):
    return {k:v for k,v in vocab(norm(text),terms).items()
            if not k.isascii() or re.search(r'(?<![A-Za-z0-9])'+re.escape(k)+r'(?![A-Za-z0-9])',norm(text))}

def direct(t,terms):
    return terms.get(norm(t.strip())) or (t if PROTECTED.fullmatch(norm(t.strip())) else None)

def cachetag(rows,i):
    b,t,l=rows[i]
    role=getattr(b,'kind',type(b).__name__)
    # Short answers and dialogue are context dependent.
    ctx=tuple(row[1] for row in rows[max(0,i-2):i+2]) if len(t)<5 or hasattr(b,'pitch') else ()
    if getattr(b,'subtitle',False):
        ctx=tuple(row[1] for row in rows if getattr(row[0],'group',None)==b.group)
    return l,role,t,ctx

def verify(rows,words):
    return [clean(source,target) if valid(source,target) else source
            for (_,source,_),target in zip(rows,words,strict=True)]

