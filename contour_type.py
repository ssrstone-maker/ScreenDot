"""Lay out Korean dialogue against the clean contour, with one glyph map per utterance."""
import re
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
import lettering
from speech_runs import phrase_colors


def transcript(parts):
    words, inks = [], []
    for a in parts:
        text = a['ko'].strip()
        if not re.fullmatch(r'#[0-9a-fA-F]{6}', a.get('ink') or ''):return
        base = tuple(bytes.fromhex(a['ink'][1:]))
        colors = phrase_colors(text,base,a.get('emphasis'),None,a.get('occurrences'))
        if not colors and a.get('emphasis'):return
        inks.extend(colors or [base]*len(''.join(text.split())))
        tokens = text.split()
        if not tokens:return
        if words and tokens[0] in ('은','는','가','이','을','를','와','과','의','에','도','만','에서','이니까','니까','일','라고'):
            words[-1] += tokens.pop(0)
        for token in tokens:
            if words and re.fullmatch(r'[?!！？.,…~♥♡]+',token):
                words[-1]+=token
            else:words.append(token)
    text=' '.join(words)
    if not 2<=len(text)<=66 or not re.search('[가-힣]',text):return
    if ''.join(text.split())!=''.join(''.join(a['ko'].split()) for a in parts):return
    return text,inks


def bands(mask, y, step, count, height):
    """Maximal contiguous space shared by every scanline in each band."""
    w=mask.shape[1]
    spans=[]
    for k in range(count):
        t=y+k*step
        active=mask[t:t+height].all(0)
        borders=np.flatnonzero(np.diff(np.r_[False,active,False]))
        if not borders.size:return
        l,r=max(borders.reshape(-1,2).tolist(),key=lambda p:p[1]-p[0]-.35*abs(p[1]+p[0]-w))
        if r-l<.75*height:return
        spans.append((l,r,t))
    return spans


def breaks(text,advance,spans,em):
    """A path must consume every character. Mid-word breaks cost more than size."""
    n=len(text)
    states={0:(0,[])}
    for k,(l,r,y) in enumerate(spans):
        following={}
        last=k+1==len(spans)
        for start,(loss,path) in states.items():
            for end in range(start+1,n+1):
                width=(advance[end]-advance[start])*em
                if width>r-l+.2:break
                if last!=(end==n) or text[end-1]==' ':continue
                split=end<n and text[end]!=' '
                if split and (not re.fullmatch('[가-힣]{2}',text[end-1:end+1]) or end-start<2):continue
                if split and (end+1==n or text[end+1] in ' .?!…！？，'):continue
                j=end+(end<n and not split)
                # Prefer a whole word when it fits on the next line. Splitting
                # after the first syllable of a fresh word is especially costly.
                cost=loss+(1-width/(r-l))**2+(3.3 if split else 0)
                if split and text[end-2]==' ':continue
                if split and ' ' in text[start:end]:cost+=1.8
                if end<n and text[end-1] in '!?！？' and not split:cost-=.14
                if end<n and re.search(r'[!?！？] ',text[start:end]):cost+=.65
                if width<1.6*em and len(spans)>1:cost+=3.9 if end-start==1 else 1.1
                if j not in following or cost<following[j][0]:
                    following[j]=(cost,path+[(start,end,l,r,y)])
        if not following:return
        states=following
    return states.get(n)


def render(text,inks,mask,weight,em_limit):
    h,w=mask.shape
    if min(h,w)<18 or h*w>1100000:return
    spec=lettering.choose('Noto Sans KR',weight,text)
    if not spec[1]:return
    metric=lettering.face(100,spec)
    advance=[0.]
    lengths={s:metric.getlength(s)/100 for s in set(text)}
    for sign in '！？':
        if sign in lengths:lengths[sign]=.57
    for s in text:advance.append(advance[-1]+lengths[s])
    colors=iter(inks)
    palette=[next(colors) if c!=' ' else None for c in text]
    # Work in whole pixels for edge clearance and in fractional ems for type.
    best=None
    maximum=min(int(em_limit),int((mask.sum()/max(1,advance[-1]))**.5*1.14),w,h,110)
    for em in range(maximum,max(9,round(maximum*.44))-1,-max(1,maximum//28)):
        if best and em*1.05<best[0]:break
        step=round(em*1.20)
        rows=min((h-em)//step+1,14,len(text))
        for count in range(max(1,int(advance[-1]*em/(w+1))),rows+1):
            spare=h-em-step*(count-1)
            for shift in (0,-.16,.16):
                y=round(spare*(.5+shift))
                spans=bands(mask,y,step,count,em)
                if not spans:continue
                if sum(b-a for a,b,_ in spans)<(advance[-1]-.32*(count-1))*em:continue
                solved=breaks(text,advance,spans,em)
                if not solved:continue
                cost,path=solved
                score=em*(1-.31*cost/count-abs(shift)*.20-.009*count)
                if not best or score>best[0]:best=score,em,path
    if not best:return
    _,em,path=best
    factor=3 if em<36 else 2
    font=lettering.face(em*factor,spec)
    canvas=Image.new('RGBA',(w*factor,h*factor))
    draw=ImageDraw.Draw(canvas)
    lines=[]
    for start,end,l,r,y in path:
        line=text[start:end]
        lines.append(line)
        x=((l+r)-(advance[end]-advance[start])*em)*factor/2
        # One baseline for all colours, punctuation and mixed digits.
        top,bottom=font.getbbox('한',anchor='ls')[1::2]
        baseline=round((y+em*.5)*factor-(top+bottom)*.5)
        for j in range(start,end):
            c=text[j]
            if palette[j] is not None:
                offset=(font.getlength(c)-lengths[c]*em*factor)/2 if c in '！？' else 0
                draw.text((round(x-offset),baseline),c,font=font,fill=palette[j],anchor='ls')
            x+=lengths[c]*em*factor
    layer=canvas.resize((w,h),Image.Resampling.LANCZOS)
    if np.any((np.asarray(layer)[:,:,3]>100)&~mask):return
    return layer,em,lines



def upright(parts,mask,weight):
    """Keep tall phrases together, reading right to left. Fit to ink bounds."""
    data=transcript(parts)
    if not data:return
    text,inks=data
    h,w=mask.shape
    x0,y0,ww,hh=cv.boundingRect(np.uint8(mask))
    if ww<10 or hh<15:return
    if w*h>850000 or len(text)>45 or not re.fullmatch(r'[가-힣 …!?！？]+',text):return
    groups=[' '.join(a['ko'].split()) for a in parts]
    if len(parts)==1:
        # Allow a natural break at a space without dividing a name.
        words=text.split()
        if len(words)>=2:
            j=min(range(1,len(words)),key=lambda k:abs(len(' '.join(words[:k]))-len(' '.join(words[k:]))))
            groups=[' '.join(words[:j]),' '.join(words[j:])]
    cols=len(groups)
    if cols>4 or (cols==1 and h<1.65*w):return
    spec=lettering.choose('Noto Sans KR',weight,text)
    if not spec[1]:return
    source_em=max((a.get('em') or 15) for a in parts)
    longest=max(len(z)-.7*z.count(' ') for z in groups)
    upper=min(source_em*1.17,ww/(1.19*cols-.19),hh/(1.04*longest))
    if upper<11:return
    for em in range(int(upper),max(10,int(upper*.66)),-1):
        step=round(1.18*em)
        left=x0+(ww-em-step*(cols-1))//2
        start=y0+(hh-round(longest*em*1.04))//2
        glyphs=[]
        for i,group in enumerate(groups):
            x=left+(cols-i-1)*step
            y=start
            for ch in group:
                if ch==' ':
                    y+=.27*em
                    continue
                v=round(y)
                if x<0 or x+em>w or v<0 or v+em>h or not mask[v:v+em,x:x+em].all():break
                glyphs.append((x,v,ch))
                y+=1.04*em
        if len(glyphs)!=len(inks):continue
        canvas=Image.new('RGBA',(w*3,h*3))
        draw=ImageDraw.Draw(canvas)
        f=lettering.face(em*3,spec)
        for (x,y,c),ink in zip(glyphs,inks):
            l,t,r,b=f.getbbox(c)
            draw.text((3*x+(3*em-r-l)//2,3*y+(3*em-b-t)//2),c,fill=ink,font=f)
        layer=canvas.resize((w,h),Image.Resampling.LANCZOS)
        if (np.asarray(layer)[:,:,3][~mask]>90).any():continue
        return layer,em,groups


def speech_room(page,box,a,blocked,scale):
    """Measure free horizontal runs on the restored page, without widening erasure."""
    if (a.get('role')!='dialogue' or not a.get('auto_margin') or a.get('angle')
            or a.get('outline') or a.get('_pen') or a.get('guards') or a.get('fx')
            or a.get('flow')!='columns' or a.get('surface') not in ('plain','gradient')
            or a.get('ink_runs') or a.get('span_colors')
            or a.get('emphasis') and not a.get('occurrences')):return
    x,y,r,b=box
    em=(a.get('em') or 16)*scale
    if not (1.4*(r-x)<b-y<=450*scale and 9*scale<=r-x<=4.3*em):return
    data=transcript([a])
    if not data or len(data[0])>32:return
    pad=min(75*scale,round(1.65*em))
    l,u=max(0,x-pad),min(page.width,r+pad)
    raw=np.asarray(page.crop((l,y,u,b)),dtype='int16')
    tone=np.median(raw[:,x-l:r-l],axis=(0,1))
    if max(tone)<180:return
    free=np.uint8(np.abs(raw-tone).max(2)<27)
    for left,top,right,bottom in blocked:
        if left<u and right>l and top<b and bottom>y:
            free[max(0,top-y):bottom-y,max(0,left-l):right-l]=0
    distance=cv.distanceTransform(np.pad(free,1),cv.DIST_L2,5)[1:-1,1:-1]
    labels=cv.connectedComponents(np.uint8(distance>max(scale,em*.08)))[1]
    hits=np.bincount(labels[:,x-l:r-l].ravel())
    if len(hits)<2 or hits[1:].max()<.45*(b-y)*(r-x):return
    mask=labels==1+hits[1:].argmax()
    weight=min(900,max(650,(a.get('weight') or 7)*100))
    solved=render(*data,mask,weight,1.12*em)
    if not solved or solved[1]<max(10*scale,.55*em):return
    layer,size,lines=solved
    # Narrow asides need a stronger face at display size. Preserve the
    # accepted breaks and check the actual outline against the same mask.
    if size<=20*scale:
        stronger=900 if size<18*scale else 800
        if weight<stronger:
            alt=render(*data,mask,stronger,1.12*em)
            if alt and alt[1:]==solved[1:]:layer=alt[0]
    if not all(len(s.strip())>=2 for s in lines):return
    return (l,y,u,b),layer,dict(direction='horizontal',em=size/scale,lines=lines)


def independent_column(style,w,h):
    """Keep narrow, standalone source columns separate from speech reflow."""
    if (not style.get('auto_margin') or style.get('speech') or style.get('paper')
            or style.get('role') not in ('caption','title','effect','text','logo')
            or style.get('flow')!='columns' or style.get('angle')
            or h<2.1*w or not re.search('[가-힣]',style.get('ko',''))):return False
    source=''.join(style.get('source','').split())
    if len(source)<2:return False
    em=(style.get('em') or h/len(source))*style.get('_output_scale',1)
    return w<=1.9*em or w*len(source)<=1.8*h


def narrow(style,w,h):
    """Unshaped dialogue, including a short reaction beside a shaped balloon."""
    if (style.get('role')!='dialogue' or not style.get('auto_margin') or
        style.get('flow')!='columns' or style.get('paper') or style.get('outline') or
        style.get('angle') or style.get('ink_runs') or style.get('span_colors') or
        style.get('_pen') or not style.get('speech') or
        style.get('surface') not in ('plain','gradient')):return
    scale=style.get('_output_scale',1)
    if not 16*scale<=w<=120*scale or not 1.45*w<=h<=500*scale:return
    if style.get('emphasis') and not style.get('occurrences'):return
    data=transcript([style])
    if not data:return
    em=(style.get('em') or 16)*scale
    mask=np.ones((h,w),bool)
    weight=min(900,max(650,(style.get('weight') or 7)*100))
    horizontal=render(*data,mask,weight,em*1.15)
    if horizontal and horizontal[1]>=max(10*scale,min(.55*em,14*scale)):
        return horizontal[0]
    # Only a genuine one-character slot can fall back to upright lettering.
    if w<1.95*em and h>2.4*w:
        resolved=upright([dict(style,em=em)],mask,weight)
        if resolved:return resolved[0]
    if horizontal:return horizontal[0]


def arrange(patch,regions,staged):
    parts=[regions[i] for i in patch.members]
    if not parts or len(parts)>16 or any(a.get('role')!='dialogue' or not a.get('auto_margin') or
        a.get('flow')!='columns' or a.get('outline') or a.get('guards') or
        a.get('surface')!='plain' or a.get('angle') or a.get('ink_runs') or
        a.get('_pen') for a in parts):return
    if any(len(a['ko'])>85 for a in parts):return
    if len(parts)>1 and len({a.get('speech') for a in parts})!=1:return
    sub=staged.candidates.get(id(patch.tile))
    if not sub or len(sub[1])!=1 or patch.mask is None:return
    if len(parts)>1 and not parts[0].get('speech'):return
    if any(a.get('emphasis') and not a.get('occurrences') for a in parts):return
    paper=np.asarray(patch.mask.convert('L'))>200
    raw=np.asarray(patch.tile)
    if not paper.any():return
    tone=np.median(raw[paper],axis=0)
    if np.median(tone)<170:return
    paper &= np.abs(raw.astype(np.int16)-tone).max(2)<32
    h,w=paper.shape
    margin=max(2,round(min(h,w)*.046))
    safe=cv.distanceTransform(np.pad(paper.astype('uint8'),1),cv.DIST_L2,5)[1:-1,1:-1]>margin
    sizes=[a.get('em') or 16 for a in parts]
    weight=min(900,max(650,round(np.median([a.get('weight') or 7 for a in parts])*100)))
    data=transcript(parts)
    if not data:return
    limit=max(16,round(np.median(sizes)*1.24))
    resolved=render(*data,safe,weight,limit)
    # A source column is a reading-order hint, not a target direction.
    # Never replace a fitting horizontal utterance with stacked characters.
    if not resolved:return
    layer,em,lines=resolved
    # Ink coverage favours thick stacked columns over readable whole words.
    # Use the fitted line height relative to the source, not painted area.
    if em<max(10,.49*np.median(sizes)):return
    sub[1][:]=[(layer,(0,0))]
    for a in parts:
        a['contour_layout']={'em':em,'lines':lines,'direction':'horizontal'}

def manuscript(a,w,h):
    """Measure a complete vertical run before rendering, including word gaps."""
    if not (a.get('_pen') and a.get('vertical') and a.get('auto_margin')):return
    if a.get('angle') or a.get('fx') or a.get('emphasis') or a.get('outline') or a.get('ink_runs'):return
    if not 11<=w<=130 or h<w*1.45 or h>1350:return
    text=' '.join(a['ko'].split())
    if not re.fullmatch(r'[가-힣 ?!.,…「」~！]+',text) or len(text)>52:return
    chars=text.replace(' ','')
    if not chars or not re.fullmatch('#[A-Fa-f0-9]{6}',a.get('ink','')):return
    slots=len(chars)+.23*text.count(' ')
    pitch_ratio=a.get('_pitch',1.10)
    em=min(w*.92,h/(slots*pitch_ratio),a.get('_column_em',0)*1.12 or (a.get('em') or w)*1.16*a.get('_output_scale',1))
    if em<8:return
    rgb=tuple(bytes.fromhex(a['ink'][1:]))
    # Keep a legible handwritten face at small sizes and moderate pressure
    # on large, heavily inked columns. Use the same face for the entire run.
    family='Gaegu' if em<21 or a.get('_column_em') else a.get('_family') or 'Gaegu'
    spec=lettering.choose(family,700 if family=='Gaegu' else 500,re.sub('[^가-힣]','',text))
    if not spec[1] or spec[0]!=family:return
    stamps={}
    for c in set(chars):
        selected=spec if '가'<=c<='힣' else lettering.choose(family,700,c)
        if not selected[1]:return
        f=lettering.face(120,selected)
        l,t,r,b=f.getbbox(c)
        im=Image.new('L',(r-l+4,b-t+4))
        ImageDraw.Draw(im).text((2-l,2-t),c,font=f,fill=255)
        if not im.getbbox():return
        stamps[c]=im.crop(im.getbbox())
    widths=[im.width for c,im in stamps.items() if '가'<=c<='힣']
    heights=[im.height for c,im in stamps.items() if '가'<=c<='힣']
    if not widths:return
    ratio=min(em/np.percentile(heights,80),w*.91/max(widths))
    pitch=em*pitch_ratio
    canvas=Image.new('L',(w*3,round(slots*pitch*3)))
    y=0
    for c in text:
        if c==' ':
            y+=pitch*.23
            continue
        stamp=stamps[c]
        scale=min(ratio,w/stamp.width,.94*em/stamp.height)
        size=tuple(max(1,round(3*scale*k)) for k in stamp.size)
        glyph=stamp.resize(size,Image.Resampling.LANCZOS)
        canvas.paste(glyph,((canvas.width-glyph.width)//2,round((y+.5*pitch)*3-glyph.height*.5)))
        y+=pitch
    if em<20:
        from PIL import ImageFilter
        canvas=Image.blend(canvas,canvas.filter(ImageFilter.MaxFilter(3)),.48)
    alpha=canvas.resize((w,min(h,round(slots*pitch))),Image.Resampling.LANCZOS)
    if not alpha.getbbox():return
    result=Image.new('RGBA',alpha.size,rgb)
    result.putalpha(alpha)
    return result.crop(alpha.getbbox())

def signature(panel,box,a,scale):
    """Inset a vertical credit where white paper ends against a tinted margin."""
    if not a.get('auto_margin') or a.get('angle') or a.get('surface')!='plain':return
    w,h=panel.size
    if not 14*scale<=w<=90*scale or not 2.5*w<h<12*w:return
    rgb=np.asarray(panel)
    white=(rgb.min(2)>236)&(np.ptp(rgb,axis=2)<16)
    if white.mean()<.55:return
    col=np.flatnonzero(white.mean(0)>.65)
    row=np.flatnonzero(white.mean(1)>.51)
    if not len(row) or not len(col):return
    x,y,r,b=box
    l,t=int(col[0]),int(row[0])
    right,bottom=int(col[-1])+1,int(row[-1])+1
    if max(l,t,w-right,h-bottom)<3*scale:return
    if right-l<.65*w or bottom-t<.75*h:return
    return x+l+scale,y+t+scale,x+right-scale,y+bottom-2*scale


def credit(page,box,a,regions,protected,scale):
    """Find space for one physical caption line without extending its erase mask."""
    from api_typeset import overlap,_lettering
    if not (a.get('auto_margin') and a.get('role')=='caption' and a.get('surface')=='plain'
            and not a.get('angle') and not a.get('outline') and not a.get('vertical')
            and not a.get('emphasis') and not a.get('fx') and '\n' not in a['ko']
            and '\n' not in a['source'] and len(a['ko'])<60):return
    x,y,r,b=box
    if not (12*scale<=b-y<=28*scale and r-x>=5*(b-y)):return
    raw=np.asarray(page.crop(box),dtype='int16')
    tone=np.median(raw,axis=(0,1))
    if min(tone)<180 or (np.abs(raw-tone).max(2)<20).mean()<.85:return
    n=min(b-y-2,round((a.get('em') or 14)*scale))
    spec=lettering.choose('Noto Sans KR',600,a['ko'])
    if not spec[1]:return
    wanted=round(lettering.face(n,spec).getlength(a['ko']))+2*scale
    if wanted>r-x:
        before,after=max(0,x-min(wanted-r+x,(r-x)//2)),min(page.width,r+min(wanted-r+x,(r-x)//2))
        pad=np.asarray(page.crop((before,y,after,b)),dtype='int16')
        clear=(np.abs(pad-tone).max(2)<22).mean(0)>.89
        for q in [*protected,*(z['box'] for z in regions if tuple(z['box'])!=tuple(a['box']))]:
            l,t,u,v=(k*scale for k in q)
            if overlap((before,y,after,b),(l,t,u,v)):
                clear[max(0,l-before):u-before]=False
        for sign in (1,-1):
            while r-x<wanted:
                j=(r if sign>0 else x-1)-before
                if not 0<=j<len(clear) or not clear[j]:break
                if sign>0:r+=1
                else:x-=1
    margin=min(8*scale,max(0,(r-x)//10))
    if r>page.width-margin and x>=margin and not any(
            overlap((x-margin,y,r,b),tuple(k*scale for k in q))
            for q in [*protected,*(z['box'] for z in regions if tuple(z['box'])!=tuple(a['box']))]):
        extra=np.asarray(page.crop((x-margin,y,x,b)),dtype='int16')
        if (np.abs(extra-tone).max(2)<22).mean()>.92:
            x-=margin
            r-=margin
    style=dict(a,weight=6,_family='Noto Sans KR',single_line=True,_size_limit=n,spacing='normal')
    try:layer=_lettering(style,r-x,b-y)
    except (OSError,ValueError,cv.error):return
    return (x,y,r,b),layer
