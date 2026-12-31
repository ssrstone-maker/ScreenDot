"""Local cost estimates and per-request receipts. Never store payloads, headers or exceptions."""
import http.client, json, math, os, re, sqlite3, ssl
from datetime import datetime
from pathlib import Path
from contextlib import closing

import screen_paths
DB=screen_paths.DATA/'api-usage.sqlite3'
# Standard, short context, per 1M. https://developers.openai.com/api/docs/pricing
# input text, output, cached text, user alarm (USD)
DEFAULT={'gpt-6-luna':[.10,.50,.01,0],'gpt-6.1-terra':[1,5,.05,0],'gpt-6.2-sol':[2,10,.10,0],
         'gpt-6.3-astra':[8,40,.40,0],'gpt-4.1-mini':[.40,1.60,.10,0]}

def rates(model,custom=None):
    a,b,c,_=(custom or {}).get(model,DEFAULT.get(model,[0]*4))
    return (a,b,c or a,a)

def estimate_text(s):
    return math.ceil(sum(.32 if ord(c)<128 else 1.25 for c in s))

def counts(t,i,o,c=0):
    return dict(text=t,image=i,out=o,cached=c,total=t+i+o)

def amount(u,p):
    if not u or not p[0] or not p[1] or u.get('text') is None:return None
    return round(((u['text']-u['cached'])*p[0]+u['cached']*p[2]+u['image']*p[3]+u['out']*p[1])/1e6,9)

def money(value):
    return '금액 미확인' if value is None else f'US$ {value:.6f}'

def describe(u,cost):
    if not u:return '사용량·비용 미확인'
    parts=f"입력 {u['total']-u['out']:,}" if u['text'] is None or not u['image'] else f"글 {u['text']:,}"
    if u['image']:parts+=f" + 이미지 {u['image']:,}"
    if u['cached']:parts+=f" (캐시 {u['cached']:,})"
    return f"{u['total']:,} 토큰  /  {parts} → 출력 {u['out']:,}  /  {money(cost)}"

def actual(raw,image):
    if not isinstance(raw,dict):return None
    d=raw.get('input_tokens_details') or {}
    n,o=raw.get('input_tokens'),raw.get('output_tokens')
    if not all(isinstance(x,int) and x>=0 for x in (n,o)):return None
    i=d.get('image_tokens') if image else 0
    c=d.get('cached_tokens',0)
    if not isinstance(i,int) or not 0<=i<=n or not isinstance(c,int) or not 0<=c<=n-i or (image and (c or d.get('text_tokens',n-i)!=n-i or (raw.get('output_tokens_details') or {}).get('text_tokens'))):
        return dict(text=None,image=i,out=o,cached=c,total=n+o)
    return counts(n-i,i,o,c)

def database():
    DB.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(DB,isolation_level=None)
    con.execute('CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY, receipt TEXT NOT NULL)')
    return con

def records():
    if not DB.exists():return []
    with closing(database()) as db:
        return [json.loads(x[0]) for x in db.execute('SELECT receipt FROM calls ORDER BY id DESC')]

class ImageConnectionLost(ValueError):
    def __init__(self,receipt):
        self.receipt=receipt.copy()
        super().__init__('연결 오류 / 과금 미확인 / 자동 재전송 없음')

class ImageOutputLimit(ValueError):
    """Retain the receipt, never partial model output or a credential."""
    def __init__(self,receipt):
        self.receipt=receipt.copy()
        super().__init__('추론을 포함한 출력 한도에 도달했습니다. '+money(receipt['cost'])+
                         ' / 자동 재시도하지 않습니다.')

def post(key,body,expected,parse,prices=None,*,whole=False,vision=None):
    model=body['model']
    if not key.startswith('sk-') or not key.isascii() or not key.isprintable() or ' ' in key:
        raise ValueError('AI 설정에서 OpenAI API 키를 확인하세요.')
    if not re.fullmatch('[a-zA-Z0-9._-]{2,80}',model) or model.startswith('sk-'):
        raise ValueError('모델 이름을 확인해 주세요.')
    image=vision is not None
    p=rates(model,prices)
    if not p[0] or not p[1]:raise ValueError('설정 → API 사용량 및 비용에서 번역 단가를 입력하세요.')
    payload=json.dumps(body).encode()
    receipt=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),kind='전체 번역·합성' if whole else '합성' if image else '번역',
                 model=model,size=vision[0] if image else '',quality=vision[1] if image else '',rates=p,
                 expected=expected,estimate=amount(expected,p),status='요청 시작 · 결과 미확인',used=None,cost=None)
    fmt=body.get('text',{}).get('format',{}).get('name')
    if fmt in ('page_v3','page_v2','selected_v2','screen_ko_v2'):
        receipt.update(schema=fmt,prompt_revision=3 if fmt=='page_v3' else 2,output_limit=body.get('max_output_tokens'))
    if image:
        count=sum(1 for m in body.get('input',[]) if isinstance(m,dict) for t in m.get('content',[]) if isinstance(t,dict) and t.get('type')=='input_image')
        if count>1:receipt.update(closeups=count-1,prompt_revision=4)
        receipt['effort']=body.get('reasoning',{}).get('effort','default')
        if whole and model=='gpt-6.3-astra' and receipt['effort'] in ('high','xhigh','max'):
            prompt=body.get('instructions','')
            receipt['prompt_revision']=8 if 'continuous credit line' in prompt else 7 if 'full span from the first' in prompt else 6
    try:
        with closing(database()) as db:
            rid=db.execute('INSERT INTO calls(receipt) VALUES (?)',(json.dumps(receipt),)).lastrowid
    except (sqlite3.Error,OSError):
        raise ValueError('API 기록을 저장할 수 없어 전송하지 않았습니다.') from None
    try:
        timeout=600 if image and body.get('max_output_tokens',0)>16000 else 300 if image else 80
        with closing(http.client.HTTPSConnection('api.openai.com',timeout=timeout,context=ssl.create_default_context())) as conn:
            conn.request('POST','/v1/responses',payload,
                         {'Authorization':'Bearer '+key,'Content-Type':'application/json'})
            r=conn.getresponse()
            receipt['http']=r.status
            if r.status!=200:
                receipt['status']='HTTP '+str(r.status)
                raise ValueError({401:'API 키를 확인하세요.',429:'API 한도나 잔액을 확인하세요.',403:'프로젝트 접근 권한을 확인하세요.',400:'모델과 요청 형식을 확인하세요.',404:'모델 이름과 접근 권한을 확인하세요.'}.get(r.status,'API 오류')+f' ({r.status})')
            receipt['status']='응답 해석 실패'
            try:
                data=json.loads(r.read())
                usage=data.get('usage')
                u=actual(usage,False)
                if image and u:
                    tokens=(usage.get('output_tokens_details') or {}).get('reasoning_tokens')
                    if type(tokens) is int and 0<=tokens<=u['out']:
                        receipt['reasoning_tokens']=tokens
                receipt.update(used=u,cost=amount(u,p))
                if data.get('status')=='incomplete':
                    reason=(data.get('incomplete_details') or {}).get('reason')
                    receipt['status']='출력 한도 도달' if reason=='max_output_tokens' else '불완전한 응답'
                if receipt['cost'] is not None and receipt['estimate'] is not None:
                    receipt['cost_delta']=round(receipt['cost']-receipt['estimate'],9)
                if u and 'reasoning_tokens' in receipt:
                    receipt['non_reasoning_output']=u['out']-receipt['reasoning_tokens']
                value=parse(data)
                if image and value is None:raise ValueError()
            except (TypeError,KeyError,IndexError,AttributeError,ValueError,OSError,OverflowError):
                if receipt['status']=='출력 한도 도달':
                    if image and whole:raise ImageOutputLimit(receipt) from None
                    raise ValueError('추론을 포함한 출력 한도에 도달했습니다. '+money(receipt['cost'])+
                                     ' / 자동 재시도하지 않습니다. 추론 강도를 낮추거나 범위를 나눠 주세요.') from None
                raise ValueError('API 응답이 불완전합니다. 요금이 발생했을 수 있습니다.') from None
            if image and data.get('status')=='incomplete':
                receipt['status']='출력 한도 도달 / 일부 응답 복구'
            elif image and whole and getattr(value,'skipped',0):
                receipt['status']='일부 영역 오류'
            elif image and whole and not value:
                receipt['status']='응답 문구 없음'
            else:
                receipt['status']='응답 일부 누락' if not image and None in value[0] else '응답 완료'
            if image:
                receipt.update(returned=len(value),skipped=getattr(value,'skipped',0))
                receipt['missing_position']=sum(bool(a.get('unlocated')) for a in value)
            else:receipt['missing_lines']=value[0].count(None)
            receipt['record_id']=rid
            return value,receipt
    except (OSError,http.client.HTTPException):
        receipt['status']='연결 오류 · 과금 미확인'
        if image and whole:raise ImageConnectionLost(receipt) from None
        raise ValueError('연결 실패 · 이미 전송된 요청은 과금될 수 있습니다. 자동 재시도하지 않습니다.') from None
    finally:
        try:
            with closing(database()) as db:
                if not db.execute('UPDATE calls SET receipt=? WHERE id=?',(json.dumps(receipt),rid)).rowcount:
                    raise sqlite3.DatabaseError()
        except (sqlite3.Error,OSError):
            raise ValueError('API 요청 후 기록 갱신 실패 · 재시도 전 OpenAI 청구 내역을 확인하세요.') from None


def record_layout(receipt,rows,issues):
    # Never retain image data, candidate strings, names, coordinates or user terms.
    if not receipt.get('record_id'):return
    receipt['layout']=dict(regions=len(rows),unplaced=len(issues),
        relocated=sum(bool(a.get('reidentified')) for a in rows),
        recovered=sum(bool(a.get('local')) for a in rows),
        review=sum(bool(a.get('warnings') or a.get('proof')) for a in rows),
        background_retry=sum(bool(a.get('second_mask')) for a in rows),
        legibility_retry=sum(bool(a.get('type_retry')) for a in rows),
        residual_suspects=sum('원문 잔여 의심' in a.get('proof',[]) for a in rows),
        quality='unverified')
    try:
        with closing(database()) as db:
            db.execute('UPDATE calls SET receipt=? WHERE id=?',(json.dumps(receipt),receipt['record_id']))
    except (sqlite3.Error,OSError):return False
    return True
