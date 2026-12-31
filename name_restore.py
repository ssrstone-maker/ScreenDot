"""Conservative readings for standalone personal credits and locality headings."""
from pathlib import Path
from functools import lru_cache
import re
import context_ko,quality,completion

@lru_cache(maxsize=1)
def people():
    try:
        with (Path(__file__).parent/'models/names/people.tsv').open(encoding='utf8') as f:
            return dict(line.strip().split('\t') for line in f if line.strip() and not line.startswith('#'))
    except (OSError,ValueError):return {}

def reading(v):
    if not v:return None
    # Long i is usually written out in proper names (unlike the long o).
    parts=[context_ko._kana_reading(word) for word in re.split(r'(?<=[きぎしじちぢにひびぴみりい])(?=い)',v.replace(' ',''))]
    if ' ' in v:
        parts=[reading(word) for word in v.split()]
    if parts and all(parts):return (' ' if ' ' in v else '').join(parts)

roles={'監督作品':'감독 작품','監督作':'감독 작품','監督':'감독','原作':'원작','主演':'주연','脚本':'각본',
       '著者':'저자','著':'지음','作':'작','撮影':'촬영','出演':'출연','演出':'연출','音楽':'음악','作画':'작화',
       '原案':'원안','製作':'제작','挿絵':'삽화','編曲':'편곡','作曲':'작곡','作詞':'작사','制作':'제작'}
def improve(s,t,terms):
    if not t or not re.search('[가-힣]',t) or quality.custom(s,terms):return
    clean=re.sub(r'[\s・:：／/＝=]','',quality.norm(s))
    if not re.fullmatch('[一-鿿々ぁ-ヺー]{4,18}',clean):return
    for role,ko in roles.items():
        prefix=clean.startswith(role)
        if not (prefix or clean.endswith(role)):continue
        name=clean[len(role):] if prefix else clean[:-len(role)]
        candidate=reading(people().get(name))
        if not candidate or quality.custom(name,terms):continue
        if candidate.replace(' ','') in re.sub(r'\s','',t):continue
        return (ko+' '+candidate) if prefix else (candidate+' '+ko)
    place=re.fullmatch(r'([一-鿿々]{3,8})(名物|名産品|市役所|駅前|特産品|観光協会|観光案内|観光案内所|市内|駅|商店街|[ァ-ヺー]{4,})',clean)
    if place:
        geo=reading(completion._regions().get(place[1]))
        match=re.fullmatch(r'([가-힣]+)\s+([가-힣 ]+)',t)
        if not geo or not match or match[1]==geo or quality.custom(place[1],terms):return
        if len(geo)<3 or len(match[2].strip())<2:return
        return geo+' '+match[2]

