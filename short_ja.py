"""Small deterministic helpers for common short labels and spoken Japanese.

Used by the low-memory CPU path. Unrecognized constructions go to MT.
"""
import re
import unicodedata
from context_ko import TERMS, NAMES

_NOUN={**TERMS, '宿題':'숙제', '仕事':'일', '勉強':'공부', '食事':'식사', '試合':'시합',
       'お茶':'차', 'ケーキ':'케이크', 'アイス':'아이스크림', 'ジュース':'주스', 'チョコ':'초콜릿',
       '糖分':'단것', '甘いもの':'단것', '甘い物':'단것', 'デザート':'디저트', 'お菓子':'과자',
       'お金':'돈', 'ご褒美':'상', 'プレゼント':'선물', '例外':'예외', '目標':'목표',
       '秘密':'비밀', '約束':'약속', '準備':'준비', '作戦':'작전', '練習':'연습', '休憩':'휴식',
       '昼休み':'점심시간', '休み':'휴일', '成長期':'성장기', '思春期':'사춘기', '試験中':'시험 중',
       '放課後':'방과 후', '春休み':'봄방학', '夏休み':'여름방학', '冬休み':'겨울방학',
       '先生':'선생님', '会長':'회장', '部下':'부하', '校長':'교장', '勇気':'용기', '元気':'기운',
       '仲間':'동료','人生':'인생','大人':'어른','子供':'아이','友達':'친구','ご飯':'밥'}
_SHORT={'いやだ':'싫어','嫌だ':'싫어','だめ':'안 돼','ダメ':'안 돼','そうか':'그래',
        'なるほど':'그렇구나','うん':'응','そうだ':'맞아','そうだよ':'맞아','そうだね':'그렇네',
        '違う':'아니야','待って':'잠깐만','どうして':'왜','なんで':'왜','もちろん':'물론이지',
        'きたない':'더러워','汚い':'더러워','おいしい':'맛있어','美味しい':'맛있어',
        'かわいい':'귀여워','可愛い':'귀여워','うるさい':'시끄러워','すごい':'대단해','痛い':'아파',
        'おはよう':'좋은 아침','ありがとう':'고마워','ごめん':'미안','ごめんね':'미안해',
        '片付けろ':'치워','やめろ':'그만해','戻れ':'돌아와','逃げろ':'도망쳐','助けて':'살려 줘'}
_CONDITIONS={'手伝ったら':'도와주면','勝ったら':'이기면','終わったら':'끝나면',
             '頑張ったら':'열심히 하면','片付けたら':'치우면','来たら':'오면',
             '食べたら':'먹으면','できたら':'성공하면','起きたら':'일어나면'}


def pair(s,syllables):
    n=ord(s[-1])-0xac00
    return s+syllables[0 if 0<=n<11172 and n%28 else 1]


def _phrase(s,terms,previous):
    if s in _SHORT:return _SHORT[s]
    if s in terms:return terms[s]
    if re.fullmatch('(?:い?や|ヤ)[ー~ぁあ]+[だダ]',s):return '싫어'
    if s=='いる' and re.search(r'誰|だれ|そこ|ここ|人が|どこ',previous):return '있어'
    if s in ('いる','要る','欲しい') and re.search('いら|要ら|欲し|いる[?？]',previous):
        return '먹을래' if re.search('おやつ|プリン|ケーキ|アイス|お菓子|食べ',previous) else '필요해'
    m=re.fullmatch(r'(?:もう)?(?:いら|要ら)(?:ない|ねー|ねえ|ん)(な|よね|の|か|よ)?',s)
    if m:return {None:'필요 없어','な':'필요 없겠네','よね':'필요 없지','の':'필요 없어','か':'필요 없냐','よ':'필요 없어'}[m[1]]
    m=re.fullmatch(r'(みんな|皆|全員|彼|彼女)(?:は|が|もう)?(帰|行|来|寝)(?:って|て|た)(?:いる|る)?(ぞ|よ|ね)?',s)
    if m:
        who={'彼':'걔','彼女':'걔'}.get(m[1],'다들')
        if s.endswith(('って','て')):return who+' '+{'帰':'돌아가','行':'가','来':'와','寝':'자'}[m[2]]
        act={'帰':'돌아갔','行':'갔','来':'왔','寝':'잠들었'}[m[2]]
        return who+' '+act+{'ぞ':'잖아','ね':'네'}.get(m[3],'어')
    m=re.fullmatch(r'(.+?)は別腹(だ|です|だよ|ですね)?',s)
    if m and m[1] in terms:
        topic=terms[m[1]]
        topic='단 건' if topic=='단것' else pair(topic,'은는')
        return topic+' 배가 따로 '+('있죠' if 'です' in s else '있어')
    m=re.fullmatch(r'(.+?)は',s)
    if m and m[1] in terms:return pair(terms[m[1]],'은는')
    m=re.fullmatch(r'(.+?)な(?:ので|んで)(?:ぇ|え|す|すよ)?',s)
    if m and m[1] in terms:
        noun=terms[m[1]]
        copula='이' if (ord(noun[-1])-0xac00)%28 else ''
        return noun+copula+('라서요' if s.endswith(('す','よ')) else '라고')
    m=re.fullmatch(r'(これ|それ|あれ)は(.+?)(だ|だよ|ですよ|です|ですね)',s)
    if m and m[2] in terms:
        noun=terms[m[2]]
        consonant=(ord(noun[-1])-0xac00)%28
        ending=('이에요' if consonant else '예요') if 'です' in m[3] else ('이야' if consonant else '야')
        return {'これ':'이건','それ':'그건','あれ':'저건'}[m[1]]+' '+noun+ending
    m=re.fullmatch(r'(.+?)の(.+)',s)
    if m and m[1] in terms and m[2] in terms:return terms[m[1]]+'의 '+terms[m[2]]
    m=re.fullmatch(r'絶賛(.+)',s)
    if m and m[1] in terms:return '한창 '+terms[m[1]]
    m=re.fullmatch(r'(.+?)ちゃん',s)
    if m and m[1] in terms:return terms[m[1]]+'짱'
    m=re.fullmatch(r'(.+?たら)(.+?)を(?:やろう|あげよう|渡そう)と思って(?:い)?た(?:んだ)?けど(?:な|ね)?',s)
    if m and m[1] in _CONDITIONS and m[2] in terms:
        return _CONDITIONS[m[1]]+' '+pair(terms[m[2]],'을를')+' 주려고 했는데'
    return None


def title_phrase(s):
    """Read fully segmented title fragments, leaving unknown nouns to MT."""
    modifiers={'不思議な':'신비한','奇妙な':'기묘한','静かな':'조용한','平和な':'평화로운',
               '小さな':'작은','大きな':'커다란','新たな':'새로운','幸せな':'행복한',
               '特別な':'특별한','危険な':'위험한','素敵な':'멋진','大切な':'소중한'}
    if s in modifiers:return modifiers[s]
    m=re.fullmatch('([一-鿿ぁ-ゖ]+な)?(異世界|魔界|学園|王国|帝国|迷宮|宇宙|英雄|勇者|魔王|少女|少年|冒険者)?'
                   '(開拓|冒険|探検|旅行|遠征|攻略|生活|成長|観察|漂流|放浪|戦争|戦闘|反逆|復讐|転生|探索)'
                   '(録|記|伝|譚|日記|物語|日誌|記録|年代記)',s)
    if not m or (m[1] and m[1] not in modifiers):return
    terms={'異世界':'이세계','魔界':'마계','学園':'학원','王国':'왕국','帝国':'제국','迷宮':'미궁',
           '宇宙':'우주','英雄':'영웅','勇者':'용사','魔王':'마왕','少女':'소녀','少年':'소년',
           '冒険者':'모험가','開拓':'개척','冒険':'모험','探検':'탐험','旅行':'여행','遠征':'원정',
           '攻略':'공략','生活':'생활','成長':'성장','観察':'관찰','漂流':'표류','放浪':'방랑',
           '戦争':'전쟁','戦闘':'전투','反逆':'반역','復讐':'복수','転生':'전생','探索':'탐색'}
    endings={'録':'록','記':'기','伝':'전','譚':'담','日記':' 일기','物語':' 이야기',
             '日誌':' 일지','記録':' 기록','年代記':' 연대기'}
    return ' '.join(filter(None,(modifiers.get(m[1]),terms.get(m[2]),terms[m[3]]+endings[m[4]])))

def short(text,previous,names):
    s=unicodedata.normalize('NFKC',text).strip()
    if not s or len(s)>90:return
    title=title_phrase(s)
    if title:return title
    # Preserve a slash-separated credit, including masked Latin identifiers.
    credit=re.fullmatch(r'([ぁ-ゖ]{2,8})([ァ-ヺー]{3,15})/\s*([a-zA-Z]{2,18})',s)
    if credit:
        import context_ko
        name=context_ko._kana_reading(credit[1])
        title=short(credit[2],previous,names)
        if name and title:return name+' '+title+' / '+credit[3]
    # A Latin suffix can be represented by an opaque token during translation.
    suffix=re.fullmatch(r'(.+?)\s+(Z+X[A-Z]{2}QZ(?:\s+Z+X[A-Z]{2}QZ)*)',s)
    if suffix and re.fullmatch('[ァ-ヺー]+|分岐|選択肢|経路|難易度|区域|作戦|任務',suffix[1]):
        stem=short(suffix[1],previous,names)
        if stem:return stem+' '+' '.join(suffix[2].split())
    if s in ('分岐','選択肢','経路','難易度','区域','作戦','任務'):
        return {'分岐':'분기','選択肢':'선택지','経路':'경로','難易度':'난이도','区域':'구역','作戦':'작전','任務':'임무'}[s]
    # Preserve the identifiers of indexed UI controls, including full-width letters.
    label=re.fullmatch(r'(分岐|選択肢|経路|ルート|難易度|区域|作戦|ステージ|任務|チーム|グループ|クラス)\s*([A-Z]|[0-9]{1,3})',s)
    if label:
        return {'分岐':'분기','選択肢':'선택지','経路':'경로','ルート':'루트','難易度':'난이도',
                '区域':'구역','作戦':'작전','ステージ':'스테이지','任務':'임무','チーム':'팀',
                'グループ':'그룹','クラス':'클래스'}[label[1]]+' '+label[2]
    if s in ('ルート分岐','経路分岐','分岐点'):return '분기점' if s=='分岐点' else '경로 분기'
    # Compact event titles often contain only loanwords. Translate only
    # fully segmented titles to avoid fabricating prose from a logo.
    if re.fullmatch('[ァ-ヺー]{3,30}',s):
        parts={'メモリアル':'메모리얼','スペシャル':'스페셜','コラボ':'컬래버',
               'イベント':'이벤트','ライブ':'라이브','バトル':'배틀','アリーナ':'아레나',
               'ミッション':'미션','ボーナス':'보너스','キャンペーン':'캠페인',
               'フェス':'페스','チャレンジ':'챌린지','クエスト':'퀘스트','ステージ':'스테이지',
               'シーズン':'시즌','ログイン':'로그인','ガチャ':'뽑기','ショップ':'상점',
               'ダンジョン':'던전','レイド':'레이드','ミニゲーム':'미니 게임','ランキング':'랭킹'}
        rest=s
        words=[]
        while rest:
            part=next((p for p in parts if rest.startswith(p)),None)
            if not part:break
            words.append(parts[part])
            rest=rest[len(part):]
        if not rest:return ' '.join(words)
    versus=re.fullmatch(r'([ァ-ヺー]{3,30})\s+vs\s+([A-Za-z0-9]{2,20})',s,re.I)
    if versus:
        title=short(versus[1],previous,names)
        if title:return title+' vs '+versus[2]
    terms={**_NOUN,**{k:v for k,v in names.items() if k in NAMES}}
    # Keep publication metadata separate from a title, especially OCR that
    # drops corner brackets. Do not ask a translation model to infer numbers.
    publication=re.fullmatch(r'(冬コミ|夏コミ|コミケ)?(新刊|新作)(.+?)(?:\s*(Vol\.\s*\d+))?',s,re.I)
    if publication:
        event,kind,title,volume=publication.groups()
        core=short(title.strip(' 『』'),previous,names)
        if core:
            return ' '.join(filter(None,[terms.get(event),terms[kind],'『'+core+'』',volume]))
    m=re.fullmatch(r'(.+?)より(\d+%)\s*(可愛|強|明る|大き|小さ)くして(?:おります|います)([!。]*)',s)
    if m and m[1] in terms:
        adj={'可愛':'귀엽','強':'강하','明る':'밝','大き':'크','小さ':'작'}[m[3]]
        return terms[m[1]]+'보다 '+m[2]+' 더 '+adj+'게 만들었습니다'+m[4].replace('。','.')
    quote=s.startswith('「') and s.endswith('」')
    if quote:s=s[1:-1]
    pieces=[]
    for segment,punc in re.findall(r'([^。、!?~\n]+)([。、!?~]*)',s):
        tr=_phrase(segment.strip(),terms,previous)
        if tr is None:return
        pieces.append(tr+punc.replace('。','.').replace('、',','))
    if pieces:
        t=' '.join(pieces)
        return '「'+t+'」' if quote else t
