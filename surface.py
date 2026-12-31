"""Structure-aware cleanup and local patch restoration."""
from pathlib import Path
import numpy as np
import cv2 as cv
from text_regions import distance
from functools import lru_cache
from screen_paths import MODELS
MODEL=MODELS/'models/restore/lama.onnx'

def isolate(crop,bg,mask):
    h,w=mask.shape
    if min(h,w)<18 or w<1.4*h or not mask.any():return mask
    delta=distance(crop,bg)
    peak=np.percentile(delta[mask>0],96)
    if peak<48:return mask
    strong=(delta>peak*.72)&(mask>0)
    if strong.mean()<.022:return mask
    # Keep mid-tone patterns away from dark / light ink cores.
    middle=(delta>=max(22,.18*peak))&(delta<peak*.68)
    if middle.sum()<.022*h*w:return mask
    colors=crop[middle].astype('int16')
    if np.mean(np.ptp(colors,axis=1)>70)>.3:return mask
    near=cv.dilate(strong.astype('uint8'),np.ones((5,5),np.uint8))
    return mask & near

def paper_mask(patch,mask,bg,fg):
    """Recover thin strokes on uniform paper without painting the OCR rectangle."""
    h,w=mask.shape
    if h<10 or w<1.65*h or not mask.any() or h*w>3500000:return
    delta=distance(patch,bg)
    rest=delta[mask==0]
    if (rest.size<.22*h*w or np.median(rest)>5 or np.percentile(rest,95)>16
            or np.mean(rest>42)>.018):return
    vec=np.float32(fg)-np.float32(bg)
    if np.max(abs(vec))<58:return
    # Verify the same substrate on opposite edges. Reject patterned backgrounds.
    edge=np.concatenate([delta[0],delta[-1],delta[:,0],delta[:,-1]])
    if (edge<17).mean()<.95:return
    diff=patch.astype('float32')-bg
    frac=(diff*vec).sum(2)/(vec@vec)
    err=np.abs(diff-frac[:,:,None]*vec).max(2)
    if (err[mask>0]>32).mean()>.04:return
    # Keep unselected borders, neighbouring text, and coloured detail intact.
    n,lab,stats,_=cv.connectedComponentsWithStats((delta>32).astype('uint8'))
    mass=np.bincount(lab[mask>0],minlength=n)
    x,y,u,v,a=stats.T
    protected=((x==0)|(y==0)|(x+u==w)|(y+v==h)|(u>.72*w)|
               ((mass==0)&((a>max(10,.024*h*h))|(u>.45*h)|(v>.45*h))))
    protected[0]=False
    guard=protected[lab]
    seed=(mask>0)&~guard
    if not seed.any():return
    radius=min(9,max(5,round(h*.19)))
    near=cv.dilate(seed.astype('uint8'),np.ones((2*radius+1,)*2,'uint8'))>0
    fringe=(delta<=30)|((err<30)&(frac>0)&(frac<1.4))
    return (seed|(near&fringe&~guard)).astype('uint8')

def plane(patch,mask):
    h,w=mask.shape
    keep=np.argwhere(mask==0)
    if len(keep)<.22*w*h or min(h,w)<6:return
    y,x=keep[::max(1,len(keep)//2400)].T
    a=np.column_stack((np.ones_like(x),x,y))
    val=patch[y,x].astype('float32')
    ok=np.ones(len(y),bool)
    for _ in range(3):
        coeff=np.linalg.lstsq(a[ok],val[ok],rcond=None)[0]
        ok=np.max(abs(a@coeff-val),1)<10
        if ok.mean()<.80:return
    if np.max(np.abs(coeff[1:])*[[w],[h]])<10:return
    return (coeff[0]+np.arange(w)[None,:,None]*coeff[1]+np.arange(h)[:,None,None]*coeff[2]).round().clip(0,255).astype('uint8')

def texture(patch,mask,max_error=4):
    """Find a repeating phase using only known neighbours and copy trusted pixels."""
    h,w=mask.shape
    if min(h,w)<10 or max(h,w)>2000:return
    clear=mask==0
    if clear.mean()<.22:return
    gray=cv.cvtColor(patch,cv.COLOR_RGB2GRAY)
    if gray[clear].std()<10:return
    scores=[]
    for axis,n in enumerate((h,w)):
        # Look for a true repeat, not simply the closest similar neighbour.
        # Adjacent offsets on broad stripes can have low error but smear edges.
        stride=max(1,round(np.sqrt(h*w/6500)))
        values=gray if axis==0 else gray.T
        valid=clear if axis==0 else clear.T
        errors={}
        for k in range(1,min(129,n//2)):
            a,b=np.s_[:-k:stride,::stride],np.s_[k::stride,::stride]
            known=valid[a]&valid[b]
            if known.sum()<70:continue
            errors[k]=cv.absdiff(values[a],values[b])[known].mean()
        for k,approx in errors.items():
            if k<3 or approx>=4:continue
            if approx>0 and approx>.42*max((errors.get(j,0) for j in range(1,k)),default=0):continue
            u,v=(slice(None,-k),slice(k,None)) if axis==0 else ((slice(None),slice(None,-k)),(slice(None),slice(k,None)))
            overlap=clear[u]&clear[v]
            if overlap.sum()<70 or gray[u][overlap].std()<9:continue
            err=cv.absdiff(patch[u],patch[v])[overlap].mean()
            if err<max_error:scores.append((err,k,axis))
            if err<.05:break
    if not scores:return
    result=patch.copy()
    for err,k,axis in sorted(scores)[:5]:
        for shift in (k,-k,2*k,-2*k):
            valid=np.roll(clear,shift,axis)
            cut=slice(0,shift) if shift>0 else slice(shift,None)
            if axis==0:valid[cut]=False
            else:valid[:,cut]=False
            take=valid&~clear
            result[take]=np.roll(result,shift,axis)[take]
            clear|=take
    if clear.mean()>.96:return cv.inpaint(result,(~clear).astype('uint8'),2,cv.INPAINT_TELEA)

def label_texture(src,box,erase):
    """Recover a repeated substrate only when its phase is verified outside the ink."""
    x,y,r,b=box
    if b-y<24 or r-x<60:return
    clear=src[y:b,x:r][~erase]
    if len(clear)<250 or clear[::max(1,len(clear)//1600)].std(0).max()<12:return
    pad=min(100,max(12,(b-y)//3))
    l,t=max(0,x-pad),max(0,y-pad)
    tile=src[t:b+pad,l:r+pad]
    part=np.s_[y-t:b-t,x-l:r-l]
    mask=np.zeros(tile.shape[:2],'uint8')
    mask[part]=erase
    base=texture(tile,mask,max_error=.95)
    if base is None:return
    restored=base[part][erase]
    if not len(restored):return
    if np.max(abs(restored.mean(0)-clear.mean(0)))>10:return
    if np.max(abs(restored.std(0)-clear.std(0)))>10:return
    return restored

@lru_cache(1)
def engine():
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(MODEL),opt,providers=['CPUExecutionProvider'])

def neural(patch,mask):
    h,w=mask.shape
    size=max(h,w)
    img=cv.copyMakeBorder(patch,0,size-h,0,size-w,cv.BORDER_REFLECT_101)
    holes=cv.copyMakeBorder(cv.dilate((mask>0).astype('uint8'),np.ones((3,3),np.uint8)),0,size-h,0,size-w,cv.BORDER_REFLECT_101)
    data=cv.resize(img,(512,512)).transpose(2,0,1)[None].astype('float32')/255
    cut=cv.resize(holes,(512,512),interpolation=cv.INTER_NEAREST)[None,None].astype('float32')
    out=engine().run(None,{'image':data,'mask':cut})[0][0].transpose(1,2,0)
    if not np.isfinite(out).all():raise ValueError('복원 결과 오류')
    if out.max()<=1.1:out=out*255
    return cv.resize(out.clip(0,255).astype('uint8'),(size,size))[:h,:w]

class TextureRepair:
    """Restore masked type in context. One budget per page, never per layer."""
    def __init__(self,pic):
        self.pic=pic
        self.remaining=2 if MODEL.is_file() else 0

    def apply(self,box,mask,base):
        h,w=mask.shape
        if not self.remaining or min(w,h)<38 or max(w,h)>620:return base
        hole=mask>0
        if not .08<hole.mean()<.63:return base
        if cv.distanceTransform(mask,cv.DIST_L2,3).max()<5:return base
        import pc_specs
        if pc_specs.advice('restore',pc_specs.machine()):
            self.remaining=0
            return base
        x,y,r,b=box
        pad=min(80,max(24,max(w,h)//4))
        l,t=max(0,x-pad),max(0,y-pad)
        patch=np.asarray(self.pic.crop((l,t,min(self.pic.width,r+pad),min(self.pic.height,b+pad))))
        target=np.s_[y-t:b-t,x-l:r-l]
        holes=np.zeros(patch.shape[:2],np.uint8)
        holes[target]=mask
        self.remaining-=1
        try:
            fill=neural(patch,holes)[target]
        except Exception:
            # Optional ONNX provider failures must leave the CPU result intact.
            self.remaining=0
            return base
        dist=cv.distanceTransform(mask,cv.DIST_L2,3)
        rim=hole&(dist<2)
        if not rim.any() or np.mean(cv.absdiff(fill,base)[rim])>36:return base
        alpha=np.clip((dist-.7)/2.5,0,1)[:,:,None]
        return np.rint(base*(1-alpha)+fill*alpha).astype(np.uint8)

def repair(image,mask,ai=False,notify=None):
    y,x=np.where(mask)
    if not len(x):return image
    result=image.copy()
    step=384 if ai else 1120
    for cy,cx in sorted(set(zip((y//step).tolist(),(x//step).tolist()))):
        top,left=cy*step,cx*step
        y0,x0=max(0,top-64),max(0,left-64)
        roi=np.s_[y0:top+step+64,x0:left+step+64]
        m=(mask[roi]>0).astype('uint8')
        tile=image[roi]
        base=texture(tile,m)
        if base is None and ai:
            if notify:notify('내 PC에서 복잡한 배경 복원 중…')
            try:base=neural(tile,m)
            except Exception:
                if notify:notify('AI 복원 불가 · 주변 픽셀로 복원합니다')
        if base is None:base=cv.inpaint(tile,m,3,cv.INPAINT_TELEA)
        sl=np.s_[top-y0:top-y0+step,left-x0:left-x0+step]
        take=m[sl]>0
        result[roi][sl][take]=base[sl][take]
    return result

def effects(crop,mask,fg,bg):
    # Estimate a distinct high-contrast rim and an offset dark drop shadow.
    if min(mask.shape)<22:return None
    err=distance(crop,fg)
    core=(err<23)&(mask>0)
    if core.mean()<.025:return None
    ring=(cv.dilate(core.astype('uint8'),np.ones((3,3),np.uint8))>0)&~core
    dark=(crop.max(2)<min(100,float(np.mean(bg))-42,float(np.mean(fg))-42))&ring
    if dark.sum()<.17*ring.sum():return None
    color=tuple(map(int,np.median(crop[dark],axis=0)))
    yy,xx=np.where(dark)
    sy,sx=np.where(ring)
    return (color,'rim' if dark.sum()>.48*len(sy) else 'shadow',
            1 if xx.mean()>=sx.mean() else -1,1 if yy.mean()>=sy.mean() else -1)

