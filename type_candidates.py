"""Compare glyphs at output size, retaining the exact translated string and ink runs."""
import math,re
import cv2 as cv
import numpy as np
from PIL import Image,ImageFilter

def lines(text,font,width):
    # Whole eojeols first. Attach closing punctuation and short particles.
    words=[]
    for w in text.split():
        if words and re.fullmatch(r'[.,?!…！？。，~♪♥♡」』)\]]+',w):
            words[-1]+=' '+w
        else:words.append(w)
    if not words or len(words)>70:return
    # A long inflected noun may be wider than a narrow balloon. Split
    # evenly, never leave a single syllable or trailing punctuation alone.
    units=[]
    forced=set()
    for word in words:
        if font.getlength(word)<=width:
            units.append(word)
            continue
        m=re.fullmatch(r'([가-힣]{6,})([.?!…！？。，~♪♥♡」』]*)',word)
        if not m:return
        stem,marks=m.groups()
        for count in range(2,len(stem)//2+1):
            chunks=[stem[len(stem)*i//count:len(stem)*(i+1)//count] for i in range(count)]
            chunks[-1]+=marks
            if max(font.getlength(v) for v in chunks)<=width:
                forced.update(range(len(units)+1,len(units)+count))
                units.extend(chunks)
                break
        else:return
    words=units
    dp={0:(0,[])}
    for i in range(len(words)):
        if i not in dp:continue
        for j in range(i+1,len(words)+1):
            if j>i+1 and j-1 in forced:break
            phrase=' '.join(words[i:j])
            span=font.getlength(phrase)
            if span>width:break
            cost=dp[i][0]+.6+(1-span/max(1,width))**2
            if j<len(words) and re.fullmatch(r'[은는을를이가과와의에만도]',words[j]):cost+=2
            if j==len(words) and i and span<width*.35:cost+=.6
            if j not in dp or dp[j][0]>cost:dp[j]=(cost,dp[i][1]+[phrase])
    if len(words) in dp:return dp[len(words)][1]

def strength(layer):
    alpha=np.asarray(layer.getchannel('A'))
    core=np.uint8(alpha>=125)
    if not core.any():return 0,0
    length=cv.arcLength
    contours=cv.findContours(core,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
    width=2*float(alpha.sum())/(255*max(1,sum(length(c,True) for c in contours)))
    return width,float(core.mean())

def reinforce(layer,amount):
    # Subpixel expansion takes the nearest *actual* ink, including tinted spans.
    raw=np.asarray(layer)
    a=raw[:,:,3]
    grown=cv.dilate(a,cv.getStructuringElement(cv.MORPH_CROSS,(3,3)))
    out=raw.copy()
    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
        nb=cv.warpAffine(raw,np.float32([[1,0,dx],[0,1,dy]]),layer.size)
        take=(a<32)&(grown>a)&(nb[:,:,3]==grown)
        out[take]=nb[take]
    out[:,:,3]=cv.addWeighted(a,1-amount,grown,amount,0)
    return Image.fromarray(out)

def choose(style,w,h,render):
    base=render(style,w,h)
    if not style.get('auto_margin') or w*h>850000 or min(w,h)<7:return base
    pen=style.get('_pen')
    caption=style.get('role')=='caption'
    if not pen and not caption:return base
    if style.get('fx') or style.get('outline') or style.get('emphasis') or style.get('span_colors'):return base
    width,density=strength(base)
    vertical=style.get('vertical')
    length=max(1,len(''.join(style['ko'].split())))
    def height(im):
        return im.height/length if vertical else min(im.height,im.width/length*1.3)
    target=1.75 if height(base)<17 else 2.1
    def score(im):
        sw,d=strength(im)
        return (min(target,sw)*2.1-max(0,sw-target*1.35)-13*max(d-.44,0)
                +min(height(im),32)*.11+min(im.width/w,im.height/h)*.65)
    if pen and vertical and style.get('_column_em') and not style.get('angle'):
        # Fit by real ink extent, never switch hands on one short line.
        goal=min(.90*w,style['_column_em'],h/length)
        chosen=base
        def column_loss(im):
            sw,d=strength(im)
            return abs(height(im)-goal)+max(0,1.5-sw)*1.5+max(0,d-.46)*16
        for factor in (1.15,1.42,1.7):
            alt=dict(style,_size_limit=round(goal*factor),spacing='tight',weight=5)
            try:other=render(alt,w,h)
            except (ValueError,OSError,cv.error):continue
            if column_loss(other)<column_loss(chosen):chosen=other
        sw,d=strength(chosen)
        return reinforce(chosen,.22) if sw<1.45 and d<.33 else chosen
    if width>target and height(base)>11:return base
    candidates=[(score(base),base)]
    def add(im,penalty):
        candidates.append((score(im)-penalty,im))
        if strength(im)[0]<target and height(im)>=7 and min(im.size)>4:
            heavy=reinforce(im,.42)
            candidates.append((score(heavy)-penalty-.025,heavy))
    add(base,0)
    for family,penalty in [(style.get('_family'),.06),('Gaegu' if pen else 'Noto Sans KR',.45)]:
        alt=dict(style,weight=8,bold=True,spacing='tight' if vertical else 'normal',_family=family)
        if height(base)<12:alt.pop('_size_limit',None)
        try:other=render(alt,w,h)
        except (OSError,ValueError,cv.error):continue
        if height(other)>=height(base)*.91:add(other,penalty)
    return max(candidates,key=lambda q:q[0])[1]

def spread(layer,width):
    # Modest tracking across empty inter-glyph gaps, no clipping.
    mask=np.asarray(layer.getchannel('A'))
    x=np.flatnonzero(mask.max(0)>20)
    cuts=(x[1:][np.diff(x)>1]+x[:-1][np.diff(x)>1])//2
    if not 1<=len(cuts)<=24:return layer
    inc=min(round(layer.height*.11),(width-layer.width)//len(cuts))
    if inc<=0:return layer
    out=Image.new('RGBA',(layer.width+inc*len(cuts),layer.height))
    left=0
    for i,right in enumerate([*cuts,layer.width]):
        out.paste(layer.crop((left,0,int(right),layer.height)),(left+i*inc,0))
        left=int(right)
    return out

def retry(a,rect,background,result):
    """Strengthen the same actual glyphs without repainting their substrate."""
    from layout_proof import inspect
    bg=background.crop(rect)
    base=np.asarray(bg,dtype=np.int16)
    image=result.crop(rect)
    pixels=np.asarray(image,dtype=np.int16)
    diff=np.abs(pixels-base).max(2)
    changed=diff>=32
    if not .012<changed.mean()<.36:return
    inner=cv.dilate(diff,cv.getStructuringElement(cv.MORPH_CROSS,(3,3)))
    # Continuous alpha transfer keeps antialiased stems smooth. Avoid
    # thickening only scattered low-alpha pixels along a diagonal.
    take=(inner>diff)&(inner>15)
    if take.sum()>.64*diff.size:return
    test=pixels.copy()
    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
        m=np.float32([[1,0,dx],[0,1,dy]])
        use=(cv.warpAffine(diff,m,image.size)==inner)&take
        val=cv.warpAffine(pixels,m,image.size)
        test[use]=np.rint(.31*val[use]+.69*pixels[use])
    check={}
    layer=Image.fromarray(np.uint8(test))
    inspect(check,bg,layer)
    h,s,c=check.get('legibility',(0,0,0))
    before=a['legibility']
    if s<=before[1] or s>before[1]+2.2 or c<before[2]*.8:return
    if check.get('proof'):return
    a['proof'].remove('획 굵기 확인')
    a.update(type_retry=True,legibility=check['legibility'])
    result.paste(layer,rect)
