"""Japanese offer grammar for quantities, event windows and publication labels."""
import re
import calendar
import quality

def spaced(s):
    """Separate a fused slash date/time only when there is one valid split."""
    pat=r'(?<![\d/])(?:(\d{4})/)?(\d{1,2})/(\d{2,4}):([0-5]\d)(?!\d)'
    def split(m):
        year,month,packed,minute=m.groups()
        if not 1<=int(month)<=12:return m[0]
        options=[]
        for n in (1,2):
            day,hour=packed[:n],packed[n:]
            if not 1<=len(hour)<=2 or len(day)!=n:continue
            if not 1<=int(day)<=calendar.monthrange(int(year or 2000),int(month))[1] or int(hour)>23:continue
            options.append((year+'/' if year else '')+month+'/'+day+' '+hour+':'+minute)
        return options[0] if len(options)==1 else m[0]
    return re.sub(pat,split,s)

def date(s):
    m=re.fullmatch(r'(期間|期限|開催期間|配信期間|販売期間)?[:：]?\s*(?:(\d{4})/)?(\d{1,2})/(\d{1,2})(?:\s*\(([月火水木金土日])\))?\s*(?:(\d{1,2})(時|:[0-5]\d))?\s*(まで|から|より|開始|終了)?([!。]*)',s)
    if not m:return
    title,year,month,day,dow,hour,mm,end,marks=m.groups()
    if not (title or end or dow) or not 1<=int(month)<=12:return
    if not 1<=int(day)<=calendar.monthrange(int(year or 2000),int(month))[1] or hour and int(hour)>29:return
    tag={'期間':'기간','期限':'기한','開催期間':'개최 기간','配信期間':'배포 기간','販売期間':'판매 기간'}
    date=(year+'/' if year else '')+month+'/'+day
    if dow:date+='('+'월화수목금토일'['月火水木金土日'.index(dow)]+')'
    if hour:date+=' '+hour+('시' if mm=='時' else mm)
    return (tag[title]+' ' if title else '')+date+{None:'','まで':'까지','から':'부터','より':'부터','開始':' 시작','終了':' 종료'}[end]+marks

def calendar_line(src):
    cal=re.fullmatch(r'(?:(\d{4})年)?(\d{1,2})月(\d{1,2})日(.*)',src)
    if cal:
        joined=(cal[1]+'/' if cal[1] else '')+cal[2]+'/'+cal[3]+' '+cal[4]
        when=date(joined.strip())
        if when:return when
def translate(raw,book):
    src=quality.norm(raw).strip().replace('增','増').replace('话','話')
    when=date(spaced(src)) or calendar_line(src)
    if when:return when
    s=re.sub(r'\s+','',src)
    suffix=s[len(s.rstrip('!?')):]
    if suffix:s=s[:-len(suffix)]
    # Require a publishing context for ambiguous stand-alone words.
    if book:
        short={'完結':'완결','完結記念':'완결 기념','完結キャンペーン':'완결 기념 행사',
               '作品':'작품','試し読み':'미리보기','注目作品':'주목할 작품','独占先行':'독점 선공개',
               '無料で読めるのは':'무료로 읽을 수 있는 곳은','待てば':'기다리면','限定':'한정',
               'フェア開催中':'이벤트 진행 중','全話':'전편','最大':'최대','単行本':'단행본',
               '祝':'축하','オトコ編':'남성 부문','オンナ編':'여성 부문','オリジナル':'오리지널',
               '激重愛':'지독한 사랑','夜':'밤','話題':'화제','限定公開':'한정 공개',
               '今だけ最大':'지금만 최대','連載開始':'연재 시작','注目作':'주목할 작품'}
        if s in short:return short[s]+suffix
        m=re.fullmatch(r'([ぁ-んァ-ヺー]{2,8})(コミックス?|ブックス?|マガジン)(限定|だけ|オリジナル)?',s)
        if m:
            import context_ko
            stem=context_ko._kana_reading(m[1])
            if stem:
                brand={'コミック':'코믹','コミックス':'코믹스','ブック':'북','ブックス':'북스','マガジン':'매거진'}
                return stem+brand[m[2]]+{None:'','限定':' 한정','だけ':'에서만','オリジナル':' 오리지널'}[m[3]]+suffix
    m=re.fullmatch(r'(待てば|今だけ|期間限定|一挙)?(最大|合計|計|全)?(\d[\d,]*)(話|巻|作品|冊|章|回|ページ)(分)?(まで)?(無料|配信中|公開中|読み放題|無料公開中|無料配信中|無料で読める)?',s)
    if m:
        intro,n,r,unit,amount,until,action=m.groups()
        parts=[{None:'','待てば':'기다리면','今だけ':'지금만','期間限定':'기간 한정','一挙':'한 번에'}[intro],
               {None:'','最大':'최대','合計':'합계','計':'총','全':'총'}[n]]
        parts.append(r+{'話':'화','巻':'권','作品':'개 작품','冊':'권','章':'장','回':'회','ページ':'페이지'}[unit]+(' 분량' if amount else '')+('까지' if until else ''))
        parts.append({None:'','無料':'무료','配信中':'서비스 중','公開中':'공개 중','読み放題':'무제한 열람','無料公開中':'무료 공개 중','無料配信中':'무료 서비스 중','無料で読める':'무료로 읽기'}[action])
        return ' '.join(p for p in parts if p)+suffix
    m=re.fullmatch(r'(?:(\d+)(巻|話|冊)分)?(無料話?|試し読み)(増量|拡大|追加)(中)?',s)
    if m and (book or m[3]!='無料'):
        unit={'話':'화','巻':'권','冊':'권'}
        return ((m[1]+unit[m[2]]+' 분량 ' if m[1] else '')+('미리보기' if m[3]=='試し読み' else '무료 회차')
                +(' 추가' if m[4]=='追加' else ' 확대')+(' 중' if m[5] else '')+suffix)
    m=re.fullmatch(r'(全話|全巻|全作品)(無料|半額)(フェア|キャンペーン)',s)
    if m:
        return {'全話':'전편','全巻':'전권','全作品':'모든 작품'}[m[1]]+(' 무료' if m[2]=='無料' else ' 반값')+' 이벤트'+suffix
    m=re.fullmatch(r'(第)?(\d+)(位)(オトコ|オンナ|男性|女性)編',s)
    if m:return ('남성' if m[4] in ('オトコ','男性') else '여성')+' 부문 '+m[2]+'위'+suffix
    m=re.fullmatch(r'(第)?(\d+)(位|弾|巻|話|周年|回|章|部)',s)
    if m:
        return m[2]+{'位':'위','弾':'탄','巻':'권','話':'화','周年':'주년','回':'회','章':'장','部':'부'}[m[3]]+suffix

def publication(rows):
    return any(l=='일본어' and re.search('漫画|マンガ|コミック|完結|全話|単行本|試し読み|無料話|最新巻|話数|独占先行|[0-9]巻',s) for _,s,l in rows)
