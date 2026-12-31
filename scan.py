"""Native-resolution OCR tiles, targeted re-reads, and recapture matching."""
import re, math, unicodedata
import numpy as np
from PIL import Image, ImageChops, ImageOps
import text_regions as tx

def shift(box,x,y):
    a,b,c,d=box
    return (a+x,b+y,c+x,d+y)

def moved(row,x,y):
    import vision,print_regions
    box,s,lang=row
    pos=shift(box,x,y)
    if getattr(box,'isolated_type',False):
        nb=type(box)(pos,box.mask,box.color,box.column,box.caption)
        if getattr(box,'microprint',False):nb.microprint=True
    elif getattr(box,'panel',False):nb=type(box)(pos,box.kind,box.color)
    elif isinstance(box,tx.Speech):
        nb=tx.Speech(pos,box.mask,box.bg,box.pitch)
        nb.__dict__.update(vars(box))
        if hasattr(box,'effect_area'):nb.effect_area=shift(box.effect_area,x,y)
    elif getattr(box,'display',False) or getattr(box,'multicolor',False):nb=type(box)(pos)
    elif isinstance(box,vision.Caption):
        l=box.logo
        logo=print_regions.Logo([shift(p,x,y) for p in l.parts],l.title,l.subtitle)
        logo.prefix,logo.split=l.prefix,l.split
        logo.uncertain=getattr(l,'uncertain',False)
        if l.prefix_box:logo.prefix_box=shift(l.prefix_box,x,y)
        nb=vision.Caption(logo,box.kind)
    elif isinstance(box,tuple) and type(box)!=tuple:
        nb=type(box)(pos)
    else:nb=pos
    if getattr(box,'tiled_word',False):nb.cells=box.cells
    if getattr(box,'ink_line',False):
        nb.__dict__.update(vars(box))
        nb.group=shift(box.group,x,y)
    return [nb,s,lang]

def windows(n):
    if n<=2050:return [(0,n,0,n)]
    step=math.ceil(n/math.ceil(n/1480))
    return [(max(0,i-190),min(n,i+step+190),i,min(n,i+step)) for i in range(0,n,step)]

def _seams(pic,mode,rows,groups,progress):
    """Check long horizontal text against the uncut detector view.
    Little type stays native. Never use a cut reading as a complete line.
    """
    import vision
    if pic.width<=2050:return rows
    a=np.asarray(pic)
    progress('분할 경계에 걸친 문구를 전체 화면과 대조 중…')
    cuts=[z for _,_,_,z in windows(pic.width)[:-1]]
    protected=[tx.bounds(lines) for lines in groups]
    candidates=vision._lines(vision._detections(a),*pic.size)
    for region in candidates:
        x,y,r,b=region
        if (r-x<2.45*(b-y) or not any(x<c-140 and r>c+140 for c in cuts)
                or any(tx.covered(region,p)>.27 for p in protected)):continue
        overlap=[row for row in rows if tx.covered(row[0],region)>.45 or tx.covered(region,row[0])>.45]
        if any((type(box)!=tuple and not getattr(box,'solid_label',False)) or
               tx.covered(region,box)>.80 for box,_,_ in overlap):continue
        if any(abs(t+d-y-b)>.6*(b-y) for (_,t,_,d),_,_ in overlap):continue
        lang=mode
        crop=a[y:b,x:r]
        variants=['japan','en','ch'] if mode=='자동' else [{'영어':'en','중국어':'ch'}.get(mode,'japan')]
        value,score=max([vision.read(crop,k) for k in variants],key=lambda pair:pair[1])
        if not re.search('[a-zA-Zぁ-ヿ一-鿿]',value):continue
        if score>=.80 and len(value)>max([len(s) for _,s,_ in overlap]+[1]):
            if lang=='자동':lang=lang_of(value)
            rows=[row for row in rows if row not in overlap]+[[region,value,lang]]
    return rows

def scan(pic,mode,progress,single):
    import vision
    import ink_lines
    if max(pic.size)<=2050:
        try:rows=single(pic,mode,progress)
        except ValueError as exc:
            if not str(exc).startswith('글자를 찾지'):raise
            rows=[]
        out=ink_lines.reconcile(pic,rows,mode,progress)
        if not out:raise ValueError('글자를 찾지 못했습니다. 언어 또는 영역을 확인하세요.')
        return vision._reading_order(out)
    cells=[(x,y) for y in windows(pic.height) for x in windows(pic.width)]
    out=[]
    for i,((x,r,l,z),(y,b,t,d)) in enumerate(cells):
        progress(f'원본 크기로 인식 중   {i+1} / {len(cells)}')
        try:found=single(pic.crop((x,y,r,b)),mode,progress)
        except ValueError as e:
            if str(e).startswith('글자를 찾지'):continue
            raise
        for row in found:
            loc=moved(row,x,y)
            import coverage_log
            coverage_log.rows('mosaic',[loc],pic)
            a,c,u,v=loc[0]
            if not (l<=(a+u)/2<z and t<=(c+v)/2<d):continue
            if any(tx.covered(loc[0],prev[0])>.68 and tx.covered(prev[0],loc[0])>.68
                   and getattr(loc[0],'kind','')==getattr(prev[0],'kind','') for prev in out):continue
            out.append(loc)
    groups=ink_lines.find(np.asarray(pic))
    out=_seams(pic,mode,out,groups,progress)
    out=ink_lines.reconcile(pic,out,mode,progress,groups)
    if not out:raise ValueError('글자를 찾지 못했습니다. 언어 또는 영역을 확인하세요.')
    if len(out)>640:
        import coverage_log
        coverage_log.event('dense',count=len(out))
    return vision._reading_order(out)

def repeat(pic,prior,lang,progress):
    import vision
    old,rows=prior
    if old.size!=pic.size:return None
    change=ImageChops.difference(pic,old).getbbox()
    if not change:return rows
    if any(getattr(b,'panel',False) or getattr(b,'ink_line',False) or getattr(b,'subtitle',False)
           or getattr(b,'isolated_type',False) or getattr(b,'planned_line',False) for b,_,_ in rows):return None
    # Expand over entire touched lines; preserve row-specific mask coordinates.
    roi=tx.expand(change,68,(pic.height,pic.width))
    affected=[]
    while True:
        touch=[r for r in rows if tx.covered(r[0],roi)]
        if len(touch)==len(affected):break
        affected=touch
        roi=tx.bounds([roi]+[tx.expand(r[0],22,(pic.height,pic.width)) for r in touch])
    if tx.area(roi)>.75*pic.width*pic.height:return None
    others=[r for r in rows if not tx.covered(r[0],roi)]
    try:new=vision.ocr(pic.crop(roi),lang,progress)
    except ValueError as e:
        if not str(e).startswith('글자를 찾지'):raise
        return None
    progress('바뀐 부분 인식 완료')
    return vision._reading_order(others+[moved(r,roi[0],roi[1]) for r in new])

def lang_of(t,evidence=''):
    if re.search('[ぁ-ヿ]',t):return '일본어'
    if not re.search('[一-鿿]',t):return '영어'
    if re.search('[发车电门场间开关读进设话网购现费页线这为对书图点过动请载称时个从务欢广东选显数张词样]',t):return '중국어'
    if re.search('[発駅円売読気込届払込割替図乗終残働雑専楽沢転掲広県辺戻仮経営沢焼込達曜訳]',t):return '일본어'
    if re.search('[ぁ-ヿ]',evidence):return '일본어'
    return '중국어'

def refine(pic,box,t,score,mode,read):
    if mode=='자동':
        lang=lang_of(t)
    else:lang=mode
    if box[3]-box[1]>box[2]-box[0] or not t:return t,score
    suspect=bool(re.search(r'[\w.-]+\.(?:org|com|net|jp|kr)\b',t,re.I))
    if score>.89 and not suspect:return t,score
    crop=pic.crop(box)
    if crop.width>1650 or crop.height>230:return t,score
    enhanced=ImageOps.autocontrast(crop.resize((crop.width*2,crop.height*2),Image.Resampling.LANCZOS))
    opt={'일본어':'japan','중국어':'ch','영어':'en'}[lang]
    alt,conf=read(np.asarray(enhanced),opt)
    if suspect and '@' not in t:
        for view in (crop,enhanced):
            s,prob=read(np.asarray(view),'en')
            mail=re.search(r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}',s)
            if prob>.76 and mail:
                orig=re.search(r'[a-zA-Z0-9_.+-]+\.[a-zA-Z]{2,}',t)
                if orig and mail[0].split('@')[-1].lower() in orig[0].lower():
                    return t[:orig.start()]+mail[0]+t[orig.end():],score
    if conf>score+.035 and len(alt)>=.78*len(t) and re.findall(r'\d+',t)==re.findall(r'\d+',alt):return alt,conf
    return t,score

def reread(pic,row,progress):
    import vision,local_engine
    box,text,lang=row
    patch=pic.crop(box)
    if getattr(box,'subtitle',False) and local_engine.pen_available():
        import ink_lines
        progress('내 PC에서 대사 다시 읽는 중…')
        values=ink_lines._visual(patch,progress)
        if len(values)==1 and re.search('[ぁ-ヿ一-鿿]',values[0]):return values[0]
        return text
    if isinstance(box,tx.Speech) and getattr(box,'handwritten',False):
        import pen_dialogue
        original=vision.vertical(pen_dialogue.window(np.asarray(pic),box))
        return pen_dialogue.review(np.asarray(pic),box,original,progress) or text
    if getattr(box,'handwritten',False) or (lang=='일본어' and patch.width>patch.height*1.2):
        if local_engine.pen_available():
            progress('내 PC 이미지 AI로 다시 읽는 중')
            value=local_engine.read_line(np.asarray(patch),progress)
            if value:return value
    if isinstance(box,tx.Speech) and lang=='일본어':
        return vision.vertical(np.asarray(ImageOps.autocontrast(patch))) or text
    return vision.read(np.asarray(ImageOps.autocontrast(patch.resize((patch.width*2,patch.height*2)))),
                       {'일본어':'japan','중국어':'ch','영어':'en'}[lang])[0] or text

