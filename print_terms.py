"""Unambiguous Japanese publishing units and credit readings."""
import re
from functools import lru_cache
from pathlib import Path
import name_restore, quality

@lru_cache(maxsize=1)
def readings():
    table={}
    path=Path(__file__).parent/'models/names/credits.tsv'
    try:
        with path.open(encoding='utf8') as f:
            for line in f:
                if line.startswith('#'):continue
                kind,name,v=line.strip().split('\t')
                options=v.split()
                if len(options)==1:table[kind,name]=options[0]
    except (OSError,ValueError):return {}
    return table

def credit(word):
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._ -]*',word):return word
    kana=readings().get(('company',word)) or name_restore.people().get(word)
    if kana:return name_restore.reading(kana)
    pub=re.fullmatch('([ぁ-ゖァ-ヺー]{2,9})(社|書店|出版|文庫)',word)
    if pub:return name_restore.reading(pub[1]+{'社':'しゃ','書店':'しょてん','出版':'しゅっぱん','文庫':'ぶんこ'}[pub[2]])
    m=re.fullmatch(r'([一-鿿々]{2,5})[ 　]?([ぁ-ゖァ-ヺー]{2,10})?',word)
    if m:
        surname=name_restore.reading(readings().get(('family',m[1])))
        if not m[2]:return surname
        given=name_restore.reading(m[2])
        if surname and given:return surname+' '+given
    if re.fullmatch('[ぁ-ゖァ-ヺー]{2,14}',word):return name_restore.reading(word)

def phrase(q,s):
    text=s.replace(' ','')
    if text.endswith(('書店','出版','社','文庫','館')) and readings().get(('company',text)):
        return credit(text)
    m=re.fullmatch(r'([一-鿿々]{2,4}|[ァ-ヺー]{2,8})(ちゃん|さん|くん)([はがをのもとに]?)',text)
    if m:
        given=credit(m[1])
        if given:
            suffix={'ちゃん':'짱','さん':' 씨','くん':' 군'}[m[2]]
            particle={'は':('는','은'),'が':('가','이'),'を':('를','을'),
                      'の':('의','의'),'も':('도','도'),'と':('와','과'),'に':('에게','에게')}
            closed=int((ord(suffix[-1])-ord('가'))%28!=0)
            return given+suffix+particle.get(m[3],('',''))[closed]
    m=re.fullmatch(r'(第?\d+)(弾|位|番目|周年)(の|から|まで)?([!！]*)',text)
    if m:
        number=m[1].lstrip('第')
        return (('제' if m[2]=='弾' and m[1].startswith('第') else '')+number+
                {'弾':'탄','位':'위','番目':'번째','周年':'주년'}[m[2]]+
                {None:'','の':'의','から':'부터','まで':'까지'}[m[3]]+m[4])
    m=re.fullmatch(r'(第?\d+作品)(無料|試し読み)(話|巻|ページ)?増量(中)?([!！]*)',text)
    if m:return phrase(q,m[1])+' '+phrase(q,text[len(m[1]):])
    m=re.fullmatch(r'(単行本|電子書籍|コミック|文庫|新作)(新刊|最新刊|新巻|最新巻)?(配信|発売|販売|公開)(中|開始|決定)?([!！]*)',text)
    if m:
        return ({'単行本':'단행본','電子書籍':'전자책','コミック':'만화','文庫':'문고본','新作':'신작'}[m[1]]+
                {None:'','新刊':' 신간','新巻':' 신간','最新刊':' 최신간','最新巻':' 최신권'}[m[2]]+
                {'配信':' 공개','発売':' 발매','販売':' 판매','公開':' 공개'}[m[3]]+
                {None:'','中':' 중','開始':' 시작','決定':' 확정'}[m[4]]+m[5])
    m=re.fullmatch(r'(全|第?\d+)(話|巻|章|冊|作品|編|部|ページ|回)(分)?(無料|公開|配信|まで|更新|試し読み|読み放題|完結)?([!！]*)',text)
    if m:
        amount,unit,section,action,end=m.groups()
        if amount=='全' and unit=='部':return
        units={'話':'화','巻':'권','章':'장','冊':'권','作品':'작품','編':'편','部':'부','ページ':'페이지','回':'회'}
        actions={'無料':' 무료','公開':' 공개','配信':' 공개','まで':'까지','更新':' 업데이트','試し読み':' 미리보기','読み放題':' 무제한 열람','完結':' 완결'}
        label=('전편' if unit in ('話','編') else '전권' if unit in ('巻','冊') else '전체 '+units[unit]) if amount=='全' else amount.replace('第','제')+units[unit]
        return label+(' 분량' if section else '')+actions.get(action,'')+end
    m=re.fullmatch(r'(無料|試し読み)(話|巻|ページ)?増量(中)?([!！]*)',text)
    if m:
        return ('무료' if m[1]=='無料' else '미리보기')+{None:' 분량','話':' 회차','巻':' 권수','ページ':' 페이지'}[m[2]]+' 확대'+(' 중' if m[3] else '')+m[4]
    m=re.fullmatch(r'(オトコ|オンナ|男性|女性|男子|女子)(編|向け|部門)(第\d+位)?',text)
    if m:
        return ('남성' if m[1] in ('オトコ','男性','男子') else '여성')+{'編':'편','向け':'용','部門':' 부문'}[m[2]]+(' '+m[3][1:-1]+'위' if m[3] else '')
    m=re.fullmatch(r'(.+?)(作品|原作|著|画|作画|監督作品)',s)
    if m:
        name=credit(m[1].strip())
        if name:return name+' '+{'作品':'작품','原作':'원작','著':'지음','画':'그림','作画':'작화','監督作品':'감독 작품'}[m[2]]
    if s.startswith('©'):
        fields=re.split('([/／・,])',s[1:].strip())
        result=[]
        for index,word in enumerate(fields):
            if index%2:result.append(word);continue
            candidate=credit(word.strip())
            if not candidate:return
            result.append(candidate)
        return '©'+''.join(result)

def polish(rows,tr,need,terms):
    import poster_map,coverage_log
    for i in need:
        box,s,_=rows[i]
        if not isinstance(box,poster_map.PrintBox) or quality.custom(s,terms or {}):continue
        t=poster_map.counters(box,s) or phrase(box,s)
        if t and t!=tr[i] and re.search('[가-힣]',t) and quality.literals(s)==quality.literals(t):
            coverage_log.event('publishing',index=i,before=tr[i],after=t)
            tr[i]=t
