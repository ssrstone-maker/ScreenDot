from pathlib import Path
from functools import lru_cache
import re,math
import numpy as np
import cv2 as cv
from composite import font,layout,render
import onnxruntime as ort
from contextvars import ContextVar
allow_nllb=ContextVar("allow_nllb",default=True)
import sentencepiece as sp
import text_regions
import small_print
import context_ko
import handwriting
import print_regions
cv.setNumThreads(2)
from screen_paths import MODELS as BASE
OCR=BASE/'lib/rapidocr/models'
MT=BASE/'models/mt'
LANG={'일본어':'jpn_Jpan','영어':'eng_Latn','중국어':'zho_Hans'}
@lru_cache(None)
def session(path):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    if Path(path).name=='comic-text-detector.onnx':
        if 'DmlExecutionProvider' not in ort.get_available_providers():
            return None
        opt.enable_mem_pattern=False
        opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(str(path),opt,providers=['DmlExecutionProvider','CPUExecutionProvider'])
    return ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])

def forward(path,x):
    s=session(path)
    return s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(x.transpose(2,0,1)[None],np.float32)})[0]

# Per-job OCR only. Keep small immutable results, never source images or tensors.
from contextvars import ContextVar
from contextlib import contextmanager
from hashlib import blake2b

_ocr_memo=ContextVar('ocr_memo',default=None)

@contextmanager
def ocr_session(memo=None):
    token=_ocr_memo.set({} if memo is None else memo)
    try:
        yield
    finally:
        _ocr_memo.reset(token)

def _memo_key(operation,rgb,model):
    pixels=np.ascontiguousarray(rgb)
    return (operation,model,pixels.shape,pixels.dtype.str,blake2b(pixels,digest_size=24).digest())

def _remember(memo,key,value):
    if len(memo)<2048:memo[key]=value
    return value

# The detector accepts float32. Round each of the 256 possible channel
# values exactly as the previous double-precision expression did.
_detector_lut=np.float32((np.arange(256)[:,None,None]/255.-[.485,.456,.406])/[.229,.224,.225])

def _detections(rgb,model=None):
    model=model or OCR/'ch_PP-OCRv4_det_infer.onnx'
    memo=_ocr_memo.get()
    if memo is not None:
        key=_memo_key('detect',rgb,model)
        if key in memo:return list(memo[key])
    h,w=rgb.shape[:2]
    ratio=min(2.5,1792/max(h,w))
    nw,nh=[max(32,round(d*ratio/32)*32) for d in (w,h)]
    im=cv.resize(rgb[:,:,::-1],(nw,nh))
    normalized=cv.LUT(im,_detector_lut) if im.dtype==np.uint8 else (im/255.-[.485,.456,.406])/[.229,.224,.225]
    prob=forward(model,normalized)[0,0]
    contours=cv.findContours((prob>.28).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    raw=[]
    for c in contours:
        a,b,u,v=cv.boundingRect(c)
        if min(u,v)<3 or cv.contourArea(c)<12:continue
        if prob[b:b+v,a:a+u].mean()<.29:continue
        raw.append((a*w/nw,b*h/nh,(a+u)*w/nw,(b+v)*h/nh))
    if memo is not None and len(raw)<=512:_remember(memo,key,tuple(raw))
    return raw

def _lines(raw,w,h):
    found=[]
    for a,b,right,bottom in raw:
        u,v=right-a,bottom-b
        pad=min(u,v)*1.20
        x,y=max(0,int(a-pad)),max(0,int(b-pad))
        x2,y2=min(w,math.ceil(right+pad)),min(h,math.ceil(bottom+pad))
        if x2-x>=5 and y2-y>=5:found.append((x,y,x2,y2))
    lines=[]
    for x,y,r,b in sorted(found):
        for i,(l,t,z,d) in enumerate(lines):
            if min(b-y,d-t)>0 and abs(y+b-t-d)<.55*min(b-y,d-t) and x-z<.22*min(b-y,d-t) and max(b-y,d-t)<1.9*min(b-y,d-t) and min(r-x,z-l)>.5*min(b-y,d-t):
                lines[i]=(l,min(y,t),max(r,z),max(d,b))
                break
        else:lines.append((x,y,r,b))
    return sorted(lines,key=lambda r:(r[1]//10,r[0]))

def boxes(rgb):
    return _lines(_detections(rgb),rgb.shape[1],rgb.shape[0])

@lru_cache(None)
def chars(path):
    return ['']+session(path).get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']

def read(crop,lang,spans=None):
    path=lang if isinstance(lang,Path) else OCR/(lang+'_PP-OCRv4_rec_infer.onnx')
    memo=_ocr_memo.get()
    if memo is not None and spans is None:
        key=_memo_key('read',crop,path)
        if key in memo:return memo[key]
        return _remember(memo,key,_read(crop,path,None))
    return _read(crop,path,spans)

def _read(crop,path,spans):
    h,w=crop.shape[:2]
    width=max(12,min(2048,round(w*48/h)))
    img=np.zeros((48,max(96,width),3),np.float32)
    img[:,:width]=cv.resize(crop[:,:,::-1],(width,48)).astype(np.float32)/127.5-1
    out=forward(path,img)[0]
    ids=out.argmax(1)
    take=(ids!=0)&(ids!=np.r_[-1,ids[:-1]])
    if not take.any():return '',0
    abc=chars(path)
    if spans is not None:
        for i in np.flatnonzero(take):
            spans.extend([(i+.5)*w*img.shape[1]/(width*len(ids))]*len(abc[ids[i]]))
    return ''.join(abc[n] for n in ids[take]).strip(),float(out.max(1)[take].mean())

def vertical(crop):
    memo=_ocr_memo.get()
    if memo is None:return _vertical(crop)
    key=_memo_key('vertical',crop,BASE)
    if key not in memo:return _remember(memo,key,_vertical(crop))
    return memo[key]

def _vertical(crop):
    root=BASE/'models/ocr'
    gray=cv.cvtColor(crop,cv.COLOR_RGB2GRAY)
    if np.median(gray)<125:gray=255-gray
    x=cv.cvtColor(cv.resize(gray,(224,224)),cv.COLOR_GRAY2RGB)
    state=forward(root/'encoder_model_quantized.onnx',x/127.5-1)
    dec=session(root/'decoder_model_quantized.onnx')
    vocab=(root/'vocab.txt').read_text('utf8').splitlines()
    ids=[2,2]
    for _ in range(80):
        n=int(dec.run(None,dict(input_ids=np.array([ids],np.int64),encoder_hidden_states=state))[0][0,-1].argmax())
        if n in (0,2,3):break
        ids.append(n)
        if len(ids)>10 and ids[-4:]==ids[-8:-4]:break
    return ''.join(vocab[n].replace('##','') for n in ids[2:] if n<len(vocab))

class Caption(tuple):
    """Keep the wordmark as a group, with its individual typographic roles."""
    caption=True
    def __new__(cls,logo,kind='title'):
        obj=super().__new__(cls,logo)
        obj.logo=logo
        obj.kind=kind
        return obj


class DisplayLine(tuple):
    poster=True

class UncertainName(tuple):
    """Isolated short title without a reading above an artist signature."""
    keep_name=True


def _credit(rgb,row):
    box,t,_=row
    if re.search(r'©|\bcopyright\b|all rights reserved|無断転載禁止',t,re.I):
        return True
    x,y,r,b=box
    if y>.60*rgb.shape[0] and re.match(r'^\s*(?:powered|designed|illustrated|created|artwork|made|published|hosted|provided)\s*by\s*\S',t,re.I):
        return True
    if (y>.78*rgb.shape[0] and (r-x)>8*(b-y) and
            re.search(r'(?:developed|published|licensed|illustrated|produced)\s*by\b',t,re.I)
            and len(re.findall(r'[A-Za-z]{2,}',t))>=4):
        return True
    # At thumbnail resolution a circled C is commonly read as @ or (C).
    if (y>.7*rgb.shape[0] and re.match(r'^\s*(?:@|\([Cc]\))\s*[A-Za-z]',t)
            and re.search(r'[/,]',t) and len(re.findall('[A-Za-z]{2,}',t))>=3):
        return True
    if (y>.80*rgb.shape[0] and re.match(r'^\s*[0OoCc©]\s*(?:19|20)\d\d\s*[A-Za-z]',t)
            and '/' in t and len(re.findall('[A-Za-z]{2,}',t))>=3):
        return True
    if (isinstance(box,text_regions.Speech) or len(t)<8 or
        (r-x)<4*(b-y) or not re.search('[a-zA-Z]',t)):
        return False
    # Recognizers often drop a leading copyright sign. Look for a ring
    # enclosing a smaller, detached letter before the first word.
    crop=rgb[y:b,x:r]
    diff=text_regions.distance(crop,text_regions.backdrop(crop))
    h=b-y
    for ratio in (.48,.6):
        ink=(diff[:,:2*h]>max(16,np.percentile(diff,97)*ratio)).astype('uint8')
        parts=sorted(cv.connectedComponentsWithStats(ink)[2][1:].tolist())
        parts=[part for part in parts if part[4]>max(2,.004*h*h)]
        if not parts:continue
        a,c,w,v,area=parts[0]
        if a>.7*h or not (.30*h<v<.95*h and .78*v<w<1.25*v and .12<area/(w*v)<.62):
            continue
        if any(a<i and c<j and i+u<a+w and j+k<c+v and .25*v<k<.75*v
               for i,j,u,k,_ in parts[1:]):
            return True
    return False


def ocr(pic,mode,progress):
    import scan
    import page_evidence
    cores=[]
    hints=[]
    def single(tile,lang,report):
        return _ocr(tile,lang,report,cores if tile is pic else None)
    try:rows=scan.scan(pic,mode,progress,single)
    except ValueError as exc:
        if not str(exc).startswith('글자를 찾지'):raise
        rows=page_evidence.review(pic,[],mode,progress,hints)
        if not rows and mode not in ('일본어','자동'):raise
    else:
        if mode in ('자동','일본어'):
            import screen_dialogue,print_review
            rows=print_review.review(pic,rows,progress)
            rows=screen_dialogue.review(pic,rows,progress)
        import block_review,print_overlap
        rows=block_review.review(pic,print_overlap.unique_rows(rows),progress)
        rows=page_evidence.review(pic,print_overlap.unique_rows(rows),mode,progress,hints)
    if mode in ('자동','일본어'):
        import pigment
        if max(pic.size)>2050:cores=_detections(np.asarray(pic))
        import print_bounds
        import rim_type
        rows=rim_type.recover(pic,cores,rows,progress)
        rows=print_bounds.separate(np.asarray(pic),pigment.reconcile(pic,cores,rows,mode))
        import transcript_lines
        if mode=='일본어' or not rows or any(l=='일본어' for _,_,l in rows):
            rows=transcript_lines.recover(pic,cores,rows,progress,hints)
            rows=transcript_lines.snug(rows,cores,pic.size)
            import print_crosscheck
            rows=print_crosscheck.compact_labels(pic,rows,cores,read)
        if not rows:
            import slanted
            rows=slanted.recover(pic,progress)
    if not rows:raise ValueError('글자를 찾지 못했습니다. 언어 또는 영역을 확인하세요.')
    return rows

def _ocr(pic,mode,progress,cores=None):
    import scan
    rgb=np.asarray(pic)
    raw=_detections(rgb)
    import coverage_log
    for q in raw:coverage_log.add('detector',q,pic=pic)
    proposals=list(raw)
    if cores is not None:cores.extend(raw)
    import panel_text
    panel,raw=panel_text.recognize(pic,raw,panel_text.detect(rgb,raw),mode,read,vertical,progress)
    rows=text_regions.speech_rows(rgb,raw,session,vertical,progress,mode)
    import micro_dialogue
    rows=micro_dialogue.recover(rgb,raw,rows,mode,progress)
    raw=[s for s in raw if not any(text_regions.covered(s,box)>.33 for box,_,_ in rows)]
    regions=_lines(raw,*pic.size)
    if not panel and not regions and not rows and 1.8<pic.width/pic.height<22 and pic.height<260:
        regions=[(0,0,*pic.size)]
    if len(regions)+len(rows)>160:coverage_log.event('dense',count=len(regions)+len(rows))
    speech=list(rows)
    if not panel and not speech:
        import poster_lines
        regions,poster_rows=poster_lines.schedule(pic,regions,mode,read,progress)
        rows.extend(poster_rows)
    regions,printed_rows=print_regions.prepare(rgb,regions,mode,read,vertical)
    if printed_rows.logos:
        for row in printed_rows:
            row[0]=DisplayLine(row[0])
    rows.extend(row for row in printed_rows if not any(
        text_regions.covered(row[0],other)>.25 for other,_,_ in speech))
    for i,box in enumerate(regions):
        progress(f'글자 읽는 중   {i+1} / {len(regions)}')
        x,y,r,b=box
        if any(text_regions.covered(box,other)>.25 for other,_,_ in speech):continue
        if speech or mode=='일본어':
            printed=small_print.refine(rgb,box,mode,read,vertical)
            if printed:
                rows.extend(printed)
                continue
        crop=rgb[y:b,x:r]
        if b-y>1.9*(r-x) and mode in ('자동','일본어'):
            t,score=vertical(crop),.8
        elif mode=='자동':
            t,score=read(crop,'japan')
            if not re.search('[ぁ-ヿ]',t):
                if re.search('[一-鿿]',t):
                    other,conf=read(crop,'ch')
                    if conf>score+.035:t,score=other,conf
                else:
                    other,conf=read(crop,'en')
                    if conf>score-.12:t,score=other,conf
        else:t,score=read(crop,{'영어':'en','일본어':'japan','중국어':'ch'}[mode])
        t,score=scan.refine(pic,box,t,score,mode,read)
        if (mode in ('자동','일본어') and re.fullmatch('[一-鿿]{2,5}',t) and
                r-x>b-y and score<.93):
            second,confidence=read(crop,'ch')
            if (confidence>.93 and second!=t and len(second)==len(t)
                    and re.fullmatch('[一-鿿]+',second) and vertical(crop)==second):
                t,score=second,confidence
        t,score,_=handwriting.refine(crop,t,score,mode,read,vertical)
        coverage_log.add('crop',box,t,score,pic,reason='인식 신뢰도 낮음' if score<.56 else None)
        if score<.56 or not re.search('[a-zA-Zぁ-ヿ一-鿿]',t):continue
        # Do not put a lone, uncertain pictogram/onomatopoeia through MT.
        if len(re.findall('[a-zA-Zぁ-ヿ一-鿿]',t))==1 and (score<.88 or (
                speech and min(b-y,r-x)>min(pic.size)*.055 and max(b-y,r-x)<2*min(b-y,r-x))):
            continue
        rows.append([box,t,mode])
    coverage_log.rows('recognition',rows,pic)
    coverage_log.rows('panel',panel,pic)
    credits=[row for row in rows if _credit(rgb,row)]
    rows=[row for row in rows if row not in credits]
    if credits:
        # A compact, isolated Latin signature on a byline below a title
        # is attribution. Retain its exact typography, including letter case.
        def byline(row):
            (x,y,r,b),s,_=row
            if not (y>.56*pic.height and re.fullmatch(r'[\w@.-]{2,25}',s,re.ASCII)):return False
            for candidate in rows:
                (l,t,z,d),title,_=candidate
                if (type(candidate[0]) is tuple and -.4*(b-y)<=y-d<1.2*(b-y) and
                        abs(l+z-x-r)<.52*(b-y) and (d-t)>1.25*(b-y)
                        and re.search('[ぁ-ヿ一-鿿]',title)):
                    if re.fullmatch('[一-鿿]{2,4}',title) and mode in ('자동','일본어'):
                        candidate[0]=UncertainName(candidate[0])
                    return True
            return False
        rows=[row for row in rows if not byline(row)]
    if panel:
        # Some decorated credits lose the copyright ring or turn it into a C.
        rows=[row for row in rows if not (re.search(r'^[cC]{1,2}\s*[A-Z]',row[1]) and
            '/' in row[1] and len(re.findall(r'[a-zA-Z]{3,}',row[1]))>=2)
            and not re.fullmatch(r'(?=[A-Z0-9+_?.\/-]*\d)[A-Z0-9+_?.\/-]{5,}',row[1])]
        rows.extend(panel)
    for logo in printed_rows.logos:
        for kind in ('prefix','title','subtitle'):
            s=getattr(logo,kind,'')
            if s:rows.append([Caption(logo,kind),s,'일본어'])
    if len(rows)>160:coverage_log.event('dense',count=len(rows))
    context=' '.join(t for _,t,_ in rows if not re.search('[ぁ-ヿ]',t))
    jp=any(scan.lang_of(t)=='일본어' for _,t,_ in rows)
    cn=bool(re.search('[发车电门场间开关读进设话网购现费页线这为对书图点过动请载称时个从务欢广东选显数张词样]',context))
    for row in rows:
        if isinstance(row[0],text_regions.Speech):
            # Small dakuten specks can turn the contracted てた into てだ.
            row[1]=re.sub(r'ってだ(?=けど|のに|んだ|から)', 'ってた',row[1])
        if mode=='자동' and not (getattr(row[0],'panel',False) and row[2]=='일본어'):
            row[2]=scan.lang_of(row[1],'あ' if jp and (not cn or getattr(row[0],'panel',False)) else '')
    import display_type,mark_layout
    rows=mark_layout.group(pic,rows,progress,read)
    rows=display_type.review(pic,rows,mode,progress)
    import text_coverage
    rows=text_coverage.recover(pic,proposals,rows,mode,progress)
    import region_recovery
    rows=region_recovery.recover(pic,proposals,rows,mode,progress)
    import print_bounds,reading_check
    rows=print_bounds.reconcile(pic,proposals,rows,mode,progress)
    rows=reading_check.review(pic,proposals,rows,mode,progress)
    if not rows:raise ValueError('글자를 찾지 못했습니다. 언어를 직접 선택하거나 글자가 크게 보이도록 캡처해 주세요.')
    return _reading_order(rows)

def _reading_order(rows):
    # Vertical dialogue within one strip reads right-to-left. A lower joined
    # bubble follows the main one. Preserve normal order for UI and headers.
    def key(row):
        box=row[0]
        x,y,r,b=box
        if getattr(box,'isolated_type',False):
            if box.column:return (y//10,-x)
            # Stacked kicker precedes its larger line, even on a shared top edge.
            if box.caption:return (y//10,b-y)
        return (y//10,x)
    ordered=sorted(rows,key=key)
    result=[]
    while ordered:
        row=ordered.pop(0)
        if not isinstance(row[0],text_regions.Speech):
            result.append(row)
            continue
        l,t,r,b=row[0]
        group=[row]
        while ordered and isinstance(ordered[0][0],text_regions.Speech):
            a,c,u,d=ordered[0][0]
            if c>=b-.30*min(b-t,d-c):break
            group.append(ordered.pop(0))
        result.extend(sorted(group,key=lambda z:-z[0][0]))
    return result

def translator():
    if not allow_nllb.get():
        raise ValueError('비영리 모델 NLLB 사용을 껐습니다.')
    return _translator()

@lru_cache(None)
def _translator():
    import cpu_runtime
    cpu_runtime.load()
    import ctranslate2 as ct
    return sp.SentencePieceProcessor(model_proto=(MT/'sentencepiece.bpe.model').read_bytes()),ct.Translator(str(MT),device='cpu',compute_type='int8',intra_threads=5)

WORDS={'設定':'설정','設定画面':'설정 화면','確認':'확인','キャンセル':'취소','戻る':'뒤로','保存':'저장','取消':'취소','确定':'확인','设置':'설정','settings':'설정','save':'저장','save changes':'변경 사항 저장','cancel':'취소','close':'닫기','open':'열기','next':'다음','back':'뒤로','continue':'계속','start game':'게임 시작','new game':'새 게임','exit':'종료','log in':'로그인','sign in':'로그인','download':'다운로드','search':'검색','privacy policy':'개인정보 처리방침'}
WORDS.update({'open settings':'설정 열기','save as':'다른 이름으로 저장','play':'재생','play game':'게임 실행','game settings':'게임 설정','audio':'오디오','controls':'조작 설정','display':'화면','graphics':'그래픽','language':'언어','select language':'언어 선택','please select your language.':'언어를 선택하세요.','please select your language':'언어를 선택하세요','sign up':'가입하기','log out':'로그아웃','sign out':'로그아웃','retry':'다시 시도','try again':'다시 시도','apply':'적용','confirm':'확인','delete':'삭제','delete all':'모두 삭제','resume':'계속하기','options':'옵션','create account':'계정 만들기','more':'더 보기','learn more':'자세히 보기','show more':'더 보기','read more':'더 읽기','yes':'예','no':'아니요','ゲーム開始':'게임 시작','スタート':'시작','お知らせ':'공지사항','続ける':'계속하기','メニュー':'메뉴','次へ':'다음','はい':'예','いいえ':'아니요','決定':'결정','ログイン':'로그인','閉じる':'닫기','开始游戏':'게임 시작','登录':'로그인','退出':'종료','返回':'뒤로','继续':'계속하기'})
WORDS.update({'auto':'자동','skip':'건너뛰기','pause':'일시 정지','continue':'계속','back':'뒤로','manual':'수동','log':'기록','history':'기록','help':'도움말','menu':'메뉴'})

def _source(t,lang):
    if lang!='일본어':return t
    t=t.replace('宿帳','宿泊名簿')
    # Supply the sentence boundary that is often omitted in manga lettering.
    return re.sub(r'(ください|下さい|ですじゃ|ますじゃ)$',r'\1。',t)

def local(rows,progress,quality=True):
    if quality:
        import local_engine
        if local_engine.available():
            return context_ko.translate(rows,progress,lightweight)
    return lightweight(rows,progress)

def lightweight(rows,progress,phrases=True):
    import short_ja,quality
    out=[]
    suffix={}
    for i,(box,source,lang) in enumerate(rows):
        m=re.fullmatch(r'(.+?)\s+('+quality.PROTECTED.pattern+r')',quality.norm(source))
        if m and ('@' in m[2] or '://' in m[2]):
            rows=list(rows);rows[i]=(box,m[1],lang);suffix[i]=m[2]
    names=context_ko.terminology([t for _,t,_ in rows])
    for i,(_,t,l) in enumerate(rows):
        value=WORDS.get(t.lower()) or quality.direct(t,{})
        if phrases and not value and l=='일본어':
            prior=' '.join(s for _,s,_ in rows[max(0,i-3):i])
            value=context_ko.publication(t) or short_ja.short(t,prior,names)
        if l=='일본어' and not value:
            m=re.fullmatch(r'(.+?月.+?日)から(.+?月.+?日)まで(休館|休業|休校|休店|休園|休診)(?:します|です)?[。.]?',t)
            if m:
                day=lambda d:d.replace('月','월 ').replace('日','일')
                value=day(m[1])+'부터 '+day(m[2])+'까지 '+dict(zip(('休館','休業','休校','休店','休園','休診'),('휴관','휴업','휴교','휴점','휴원','휴진')))[m[3]]+'합니다'
        out.append(value)
    for lang,code in LANG.items():
        idx=[i for i,row in enumerate(rows) if row[2]==lang and not out[i]]
        for k in range(0,len(idx),12):
            progress(f'내 PC에서 번역 중   {sum(bool(t) for t in out)} / {len(rows)}')
            batch=idx[k:k+12]
            if not allow_nllb.get():
                # Preserve the source for the pending/recovery path. Don't
                # silently start a paid translation or invent a target.
                for i in batch:out[i]=rows[i][1]
                continue
            tok,model=translator()
            inputs=[[code]+tok.encode(_source(rows[i][1],lang),out_type=str)+['</s>'] for i in batch]
            results=model.translate_batch(inputs,target_prefix=[['kor_Hang']]*len(batch),beam_size=2,max_decoding_length=180,no_repeat_ngram_size=4)
            for i,res in zip(batch,results):
                out[i]=tok.decode(res.hypotheses[0][1:]).strip()
    for i,(_,t,lang) in enumerate(rows):
        if lang=='일본어' and ('宿帳' in t or '宿泊名簿' in t):
            out[i]=re.sub(r'숙[소박]\s*(?:명단|목록|명부)', '숙박부', out[i])
        if lang=='일본어' and re.search('(?:しますか|めますか)[?？]?$',t):
            out[i]=re.sub(r'해\s*보세요[?.]?$', '할까요?', out[i])
    for i,extra in suffix.items():out[i]=out[i]+' '+extra
    return out
