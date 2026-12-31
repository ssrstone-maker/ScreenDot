"""Mask-limited restoration for retries and reversed captions."""
import numpy as np
import cv2 as cv
from PIL import Image,ImageDraw
import re
import lettering
import text_regions as tx

def colors(raw):
    # Infer contrast polarity from the direction of strong changes within
    # each channel, with the background estimated from both the sides and interior.
    pixels=raw.reshape(-1,3)
    rim=np.vstack((raw[0],raw[-1],raw[:,0],raw[:,-1]))
    bg=np.median(pixels,0)
    edge=np.median(rim,0)
    if np.max(abs(edge-bg))<40:bg=edge
    gray=cv.cvtColor(raw,cv.COLOR_RGB2GRAY).astype('float32')
    delta=gray-bg@np.array([.299,.587,.114])
    dark,light=np.percentile(delta,[4,96])
    if max(-dark,light)<46:return
    v=-delta if -dark>light else delta
    top=np.percentile(v,96)
    sel=v>max(28,.4*top)
    if not .018<sel.mean()<.57:return
    n,l,s,_=cv.connectedComponentsWithStats(sel.astype('uint8'))
    h,w=gray.shape
    keep=(s[:,4]>=2)&(s[:,2]<.95*w)&(s[:,3]<.98*h)
    keep[0]=False
    mask=keep[l].astype('uint8')
    if mask.mean()<.018 or mask.sum()<sel.sum()*.48:
        # Isolate high-contrast type inside a fine rectangular frame, even
        # where JPEG blur has joined the frame and letter strokes.
        if max(h,w)<2.5*min(h,w) or min(h,w)<16:return
        white=raw.min(2)>225
        black=raw.max(2)<32
        core=white if light>-dark else black
        if not .052<core.mean()<.36:return
        if h>w:core=core.T.copy()
        margin=core.shape[0]//5
        band=core.mean(1)
        sides=np.flatnonzero(band>.29)
        before=sides[sides<margin]
        after=sides[sides>=len(band)-margin]
        if not len(before) or not len(after):return
        core[:before[-1]+1]=False
        core[after[0]:]=False
        core[:,core.mean(0)>.57]=False
        if min(v.mean() for v in np.array_split(core,4,axis=1))<.035:return
        mask=(core.T if h>w else core).astype('uint8')
    fg=np.median(raw[(mask>0)&(v>=top*.85)],axis=0) if np.any((mask>0)&(v>=top*.85)) else np.median(raw[mask>0],axis=0)
    return mask,tuple(map(int,fg)),tuple(map(int,bg))

def compose(raw,alpha,scale,fg,outline=None):
    info=colors(raw)
    if info is None:
        pixels=raw.reshape(-1,3)
        if pixels.std(0).max()<4:
            tile=Image.fromarray(raw).resize(alpha.size)
            tile.paste(fg,(0,0,*tile.size),alpha)
            return tile
        # Dense two-tone print can run all the way to both crop edges.
        samples=np.unique(pixels[::max(1,len(pixels)//4096)],axis=0)
        if len(samples)!=2 or np.max(np.ptp(samples,0))<90:return
        activity=(raw[:,:,0]==samples[0,0])
        if min(activity.mean(),1-activity.mean())<.12 or np.mean(np.diff(activity,axis=1))<.10:return
        bg=tuple(map(int,samples[np.argmax(abs(samples.astype(float)-fg).max(1))]))
        tile=Image.new('RGB',alpha.size,bg)
        tile.paste(fg,(0,0,*tile.size),alpha)
        return tile
    mask,color,bg=info
    radius=max(1,min(5,round(min(mask.shape)*.055)))
    mask=cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2))
    if mask.mean()>.93:return
    ground=raw[mask==0]
    if len(ground)<10:return
    if np.max(np.std(ground,0))<6:
        clean=raw.copy()
        clean[mask>0]=np.median(ground,0)
    else:clean=cv.inpaint(raw,mask,3,cv.INPAINT_NS)
    tile=Image.fromarray(clean)
    if tile.size!=alpha.size:tile=tile.resize(alpha.size,Image.Resampling.BICUBIC)
    if np.max(np.abs(np.array(color)-bg))<82:color=fg
    rect=(0,0,*tile.size)
    if outline or np.std(ground,0).max()>28:
        pad=max(1,round(min(alpha.size)*.027))
        edge=cv.dilate(np.asarray(alpha),cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*pad+1,)*2))
        tile.paste(outline or bg,rect,Image.fromarray(edge))
    tile.paste(color,rect,alpha)
    return tile

class Reverse(tuple):
    pass

def labels(pic,rows):
    # Search for filled, coloured fields with a distinct inner boundary.
    # A single OCR box may include light-on-dark label and dark-on-light value.
    if not rows or pic.width*pic.height>18000000:return rows
    rgb=np.asarray(pic)
    mask=(np.ptp(rgb,2)>68).astype('uint8')
    parts=cv.connectedComponentsWithStats(mask)[2][1:]
    valid=[(x,y,x+w,y+h) for x,y,w,h,k in parts.tolist() if 12<=h<=pic.height*.38 and
            1.6*h<w<10*h and k>.43*w*h]
    output=[]
    for row in rows:
        q,s,lang=row
        x,y,r,b=q
        if lang!='일본어' or not re.search('[ぁ-ヺ一-鿿]',s) or b-y>r-x or getattr(q,'caption',False):
            output.append(row);continue
        for rect in valid:
            a,c,z,d=rect
            if not (.52*(b-y)<d-c<1.35*(b-y) and abs(c+d-y-b)<.35*(b-y) and a-.15*(z-a)<x<a+.35*(z-a)):continue
            if r<a+.62*(z-a):continue
            if any(other!=q and tx.covered(other,rect)>.15 for other,_,_ in rows):continue
            raw=rgb[c:d,a:z]
            edge=(d-c)//6
            region=raw[2:-2,edge:-edge]
            if not region.size:continue
            vivid=region[np.ptp(region,2)>90]
            if not len(vivid):continue
            bg=np.median(vivid,0)
            light=region.min(2)>213
            if not .065<light.mean()<.54 or np.ptp(bg)<62 or (abs(region-bg).max(2)<32).mean()<.32:continue
            if r>z+.25*(z-a):
                m=re.fullmatch(r'([ぁ-ヿ一-鿿々]{1,10})\s*([0-9０-９￥¥].+)',s)
                if not m:continue
                label=m[1]
                tail=[(z+edge,y,r,b),m[2],lang]
            else:label=s;tail=None
            if len(label)>(z-a)/(d-c)*2.45:continue
            field=Reverse(rect)
            field.color=tuple(map(int,bg))
            output.append([field,label,lang])
            if tail:output.append(tail)
            break
        else:output.append(row)
    return output

def paint(pic,rows,tr,family):
    import composite
    patches={}
    for i,((q,s,l),t) in enumerate(zip(rows,tr)):
        if not t or t==s:continue
        if isinstance(q,tx.Speech) and not getattr(q,'effect',False):
            import form_paint
            x,y,r,b=q
            w,h=r-x,b-y
            if h<2*w or w<15 or x<8 or r+8>pic.width:continue
            raw=np.asarray(pic.crop((x-8,y,r+8,b)))
            sides=np.vstack((raw[:,:6].reshape(-1,3),raw[:,-6:].reshape(-1,3)))
            bg=np.median(sides,0)
            if np.ptp(bg)<36 or (abs(sides-bg).max(1)<16).mean()<.9:continue
            ink=raw[:,8:-8]
            dark=ink.mean(2)<bg.mean()-55
            if not .08<dark.mean()<.56:continue
            fg=tuple(map(int,np.median(ink[dark],0)))
            letters=re.sub(r'\s','',t)
            if not re.fullmatch('[가-힣]{2,14}',letters) or h/len(letters)<w*.55:continue
            tile=Image.new('RGB',(w,h),tuple(map(int,bg)))
            for k,ch in enumerate(letters):
                step=h/len(letters)
                alpha=form_paint.glyphs(ch,w-4,round(step*.91),family,740)
                if alpha is None:break
                left=(w-alpha.width)//2
                top=round((k+.5)*step-alpha.height/2)
                tile.paste(fg,(left,top,left+alpha.width,top+alpha.height),alpha)
            else:patches[i]=(tuple(q),tile,Image.new('L',(w,h),255),fg,None)
            continue
        if not isinstance(q,Reverse):
            if type(q)==tuple and re.search('[ぁ-ヺ一-鿿]',s) and re.search('[가-힣]',t):
                patch=outlined(pic,q,t,family)
                if patch:patches[i]=patch
            continue
        raw=np.asarray(pic.crop(q))
        h,w=raw.shape[:2]
        pad=max(2,round(h*.3))
        region=raw[:,pad:-pad]
        white=region.min(2)>208
        ys=np.flatnonzero(white.mean(1)>.065)
        if not len(ys):continue
        color=tuple(map(int,np.median(region[white],axis=0)))
        spec=lettering.choose(family or lettering.SANS,720,t)
        f,lines=composite.layout(t,w-2*pad,h-2,True,h*.82,False,spec)
        if not f or len(lines)!=1:continue
        face=lettering.face(f.size*3,spec)
        alpha=Image.new('L',(w*3,h*3))
        left,top,right,bottom=face.getbbox(t)
        ImageDraw.Draw(alpha).text(((w*3-right-left)//2,(h*3-bottom-top)//2),t,font=face,fill=255)
        ink=alpha.resize((w,h),Image.Resampling.LANCZOS)
        tile=Image.fromarray(raw.copy())
        mask=np.zeros((h,w),np.uint8)
        mask[1:-1,pad:-pad]=255
        tile.paste(q.color,(0,0,w,h),Image.fromarray(mask))
        tile.paste(color,(0,0,w,h),ink)
        patches[i]=(tuple(q),tile,Image.fromarray(mask),None,None)
    return patches
def verify_tokens(pic,rows,views):
    import vision,unicodedata,coverage_log
    from difflib import SequenceMatcher
    from coverage_rescue import REC
    if not views or not REC.exists():return rows
    norm=lambda s:re.sub(r'\s','',unicodedata.normalize('NFKC',s)).replace('×','x')
    lines=[unicodedata.normalize('NFKC',line.strip()) for v in views if isinstance(v,str) for line in v.splitlines()]
    out=list(rows)
    for i,(q,s,l) in enumerate(rows):
        if l!='일본어' or not re.search(r'\d',s) or q[2]-q[0]<2*(q[3]-q[1]):continue
        near=[v for v in lines if norm(v)!=norm(s) and .70<len(norm(v))/max(1,len(norm(s)))<1.5 and
              SequenceMatcher(None,norm(v),norm(s)).ratio()>.76]
        if not near:continue
        read,confidence=vision.read(np.asarray(pic.crop(q)),REC)
        if confidence<.83:continue
        if re.match(r'¥\d',norm(read)) and norm(read)[1:]==norm(s) and any(norm(read) in norm(v) for v in near):
            new='¥'+s
        else:
            def tokens(v):return re.findall(r'[a-zA-Z0-9]+',norm(v))
            choices=[v for v in near if tokens(v)==tokens(read) and
                     SequenceMatcher(None,norm(v),norm(read)).ratio()>.90 and len(norm(v))>=len(norm(s))-.5]
            if not choices:continue
            new=max(choices,key=lambda v:SequenceMatcher(None,norm(v),norm(read)).ratio())
            if re.search('[가-힣]',new) or not re.search('[ぁ-ヿ一-鿿]',new):continue
        coverage_log.event('token_recheck',source=s,after=new,box=tuple(q))
        out[i]=[q,new,l]
    return out

def outlined(pic,q,t,family):
    # Find a shared light rim enclosing several colours of print.
    # Work inside its external contour, not its padded OCR rectangle.
    import form_paint
    x,y,r,b=map(int,q)
    h,w=b-y,r-x
    if h<32 or w<2.6*h or w*h>1500000:return
    raw=np.asarray(pic.crop(q))
    n,ids,stats,_=cv.connectedComponentsWithStats((raw.min(2)>197).astype('uint8'))
    for j,(l,u,a,c,count) in enumerate(stats[1:].tolist(),1):
        if a<.60*w or c<.4*h or count<.12*a*c or min(l,u,w-l-a,h-u-c)<1:continue
        contours=cv.findContours((ids==j).astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        region=cv.drawContours(np.zeros((h,w),np.uint8),contours,-1,1,-1)
        inside=(region>0)&(np.ptp(raw,2)>105)
        if inside.sum()<.12*a*c:continue
        hsv=cv.cvtColor(raw,cv.COLOR_RGB2HSV)
        hist=np.bincount(hsv[:,:,0][inside]//20,minlength=9)
        if (hist>.06*hist.sum()).sum()<3:continue
        # Sample each letter run, including colour changes along the baseline.
        bands=[]
        for sl in np.array_split(np.arange(l,l+a),min(12,max(4,len(t.strip())))):
            pixels=raw[:,sl][inside[:,sl]]
            if len(pixels)<15:break
            bands.append(np.median(pixels,0))
        if len(bands)<4:continue
        rim=max(2,round(c*.083))
        alpha=form_paint.glyphs(t,a-2*rim,c-2*rim,family,880)
        if not alpha:return
        clean=cv.dilate(region,np.ones((5,5),np.uint8))
        # Rebuild repeating textures from columns with matching end caps.
        base=cv.inpaint(raw,clean,4,cv.INPAINT_NS)
        rgb=np.asarray(pic)
        if y>h and b+h<pic.height:
            known=(clean==0)&(raw.min(2)<170)
            best=12.
            for shift in list(range(-h,-c))+list(range(c,h)):
                alt=rgb[y+shift:b+shift,x:r]
                mismatch=cv.absdiff(raw,alt).mean(2)
                if known.sum()<.1*h*w:break
                cost=np.percentile(mismatch[known],65)
                if cost<best and (alt[clean>0].min(1)>190).mean()<.01:
                    best=cost
                    base[clean>0]=alt[clean>0]
        ink=np.zeros((h,w),np.uint8)
        left=l+(a-alpha.width)//2
        top=u+(c-alpha.height)//2
        ink[top:top+alpha.height,left:left+alpha.width]=np.asarray(alpha)
        stroke=cv.dilate(ink,cv.getStructuringElement(cv.MORPH_ELLIPSE,(rim*2+1,)*2))
        tile=Image.fromarray(base)
        tile.paste((255,255,255),(0,0,w,h),Image.fromarray(stroke))
        fill=cv.resize(np.uint8([bands]),(alpha.width,alpha.height))
        tile.paste(Image.fromarray(fill),(left,top),alpha)
        return tuple(q),tile,Image.fromarray(np.uint8((clean>0)|(stroke>0))*255),None,None
