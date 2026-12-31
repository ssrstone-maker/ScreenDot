"""Segment simple handwritten horizontal Japanese pages for local visual OCR."""
import re

import cv2 as cv
import numpy as np

import local_engine


LIMIT=16


class PenLine(tuple):
    """Original pixel bounds with a line-specific mask and a non-overlapping typesetting box."""
    handwritten=True

    def __new__(cls,box,mask,bg):
        obj=super().__new__(cls,box)
        obj.mask=mask
        obj.bg=bg
        obj.drawbox=tuple(box)
        return obj


def _peaks(mask,pitch):
    """Find a common baseline slope by maximizing projection-profile concentration."""
    h,w=mask.shape
    yy,xx=np.where(mask)
    stride=max(1,len(yy)//70000)
    yy,xx=yy[::stride],xx[::stride]-w/2
    pad=round(.21*w)+pitch
    def profile(slope):
        shifted=np.rint(yy+xx*slope+pad).astype(np.int32)
        signal=np.bincount(shifted,minlength=h+2*pad).astype(np.float32)
        return cv.GaussianBlur(signal[:,None],(1,0),sigmaX=0,sigmaY=pitch*.12)[:,0]
    angles=np.linspace(-.18,.18,49)
    slope=max(angles,key=lambda a:np.square(profile(a)).sum())
    signal=profile(slope)
    high=cv.dilate(signal,np.ones((max(3,round(pitch*.8)|1),1),np.uint8))[:,0]
    candidates=np.flatnonzero((signal==high)&(signal>signal.max()*.05))
    peaks=[]
    for p in candidates:
        if peaks:
            prev=peaks[-1]
            if (p-prev<.73*pitch or
                    signal[prev:p].min()>.5*min(signal[prev],signal[p])):
                if signal[p]>signal[prev]:
                    peaks[-1]=p
                continue
        peaks.append(p)
    cuts=[a+np.argmin(signal[a:b])-pad for a,b in zip(peaks,peaks[1:])]
    return slope,np.array(peaks)-pad,cuts


def _line(rgb,labels,ids,stats,pitch):
    """Grow the actual strokes just enough to clear their antialiasing."""
    h,w=rgb.shape[:2]
    a,c,u,v,m=stats[ids].T
    if m.sum()<.02*pitch*pitch:
        return
    x,y,r,b=map(int,(a.min(),c.min(),(a+u).max(),(c+v).max()))
    if max(r-x,b-y)<.48*pitch or r-x<.58*(b-y):
        return
    margin=max(2,round(pitch*.13))
    x,y,r,b=max(0,x-margin),max(0,y-margin),min(w,r+margin),min(h,b+margin)
    zone=labels[y:b,x:r]
    include=np.zeros(len(stats),np.uint8)
    include[ids]=1
    mask=include[zone]
    radius=max(1,min(5,round(pitch*.036)))
    mask=cv.dilate(mask,np.ones((2*radius+1,)*2,np.uint8))
    mask[(zone>0)&(include[zone]==0)]=0
    region=rgb[y:b,x:r]
    paper=region[mask==0]
    if not paper.size:
        return
    bg=np.median(paper[::max(1,len(paper)//10000)],axis=0).astype(np.uint8)
    return PenLine((x,y,r,b),mask,bg)


def segment(rgb):
    """Locate lines without using recognition results or reference transcriptions."""
    h,w=rgb.shape[:2]
    if min(w,h)<7:
        return []
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    if np.median(gray)<100:
        gray=255-gray
    window=max(15,min(101,int(min(h,w)*.05)))|1
    ink=cv.adaptiveThreshold(gray,255,cv.ADAPTIVE_THRESH_MEAN_C,cv.THRESH_BINARY_INV,window,23)
    _,labels,stats,centers=cv.connectedComponentsWithStats(ink)
    x,y,u,v,m=stats.T
    # A high-contrast photo edge or a ruled line must not set the character scale.
    keep=((u<w*.90)&(v<h*.92)&(m>max(1,min(h,w)**2*6e-6))&
          ((v<15*u)|(v<=20))&((u<17*v)|(u<=20)))
    keep[0]=False
    if not keep.any():
        return []
    mass=np.bincount(v[keep],weights=m[keep]).cumsum()
    pitch=max(7,round(np.searchsorted(mass,.74*mass[-1])*1.1))
    keep &= (v<2.25*pitch)&(u<6*pitch)
    if not keep.any():
        return []
    slope,peaks,cuts=_peaks(keep[labels],pitch)
    baseline=centers[:,1]+(centers[:,0]-w/2)*slope
    buckets=np.searchsorted(cuts,baseline)
    lines=[]
    for i,peak in enumerate(peaks):
        ids=np.flatnonzero(keep&(buckets==i)&(abs(baseline-peak)<.94*pitch))
        if not ids.size:
            continue
        box=_line(rgb,labels,ids,stats,pitch)
        if box is not None:
            lines.append(box)
        if len(lines)>LIMIT:
            raise ValueError(f'손글씨는 한 번에 {LIMIT}줄까지 읽습니다. 가로쓰기 부분을 나눠 캡처해 주세요.')
    # Adjacent tilted lines can have overlapping axis-aligned rectangles.
    # Crop each by its own ink, but reserve separate bands for straight Korean.
    centers=[(box[1]+box[3])//2 for box in lines]
    for i,box in enumerate(lines):
        x,y,r,b=box
        if i:
            y=max(y,(centers[i-1]+centers[i])//2)
        if i+1<len(lines):
            b=min(b,(centers[i]+centers[i+1])//2)
        box.drawbox=(x,y,r,b)
    return [line for line in lines if line.drawbox[3]-line.drawbox[1]>=6]


def recognize_with_recovery(pic,mode,progress):
    """Keep handwriting as the primary pass, then recover uncovered print."""
    import vision,region_recovery,block_review
    try:rows=ocr(pic,mode,progress)
    except ValueError as exc:
        if not str(exc).startswith('일본어 손글씨를 읽지'):raise
        return vision.ocr(pic,mode,progress)
    if max(pic.size)>2050:
        # The normal scan tiles full-resolution images and carries masks.
        try:extra=vision.ocr(pic,mode,progress)
        except ValueError as exc:
            if not str(exc).startswith('글자를 찾지'):raise
            return rows
        for row in extra:
            if not region_recovery._covered(row[0],rows):rows.append(row)
        return vision._reading_order(rows)
    recovered=region_recovery.recover(pic,vision._detections(np.asarray(pic)),rows,mode,progress)
    if len(recovered)==len(rows):return rows
    return block_review.review(pic,vision._reading_order(recovered),progress)

def ocr(pic,mode,progress):
    if mode not in ('자동','일본어','손글씨'):
        raise ValueError('손글씨 인식은 일본어 가로쓰기를 지원합니다.')
    rgb=np.asarray(pic.convert('RGB') if pic.mode!='RGB' else pic)
    progress('손글씨의 줄을 찾고 있습니다…')
    import text_regions,vision
    raw=vision._detections(rgb)
    import poster_lines
    import ink_lines
    if (poster_lines.use_print(rgb,raw,vision.read) or
            any(len(lines)>1 and any(text_regions.covered(rect,text_regions.bounds(lines))>.4 for rect in raw)
                for lines in ink_lines.find(rgb))):
        progress('삽화와 인쇄 문구를 분리하는 중…')
        return vision.ocr(pic,mode,progress)
    if any(b-y>3.2*(r-x) and b-y>=36 for x,y,r,b in raw):
        def report(message):progress(message)
        report.force_pen=True
        rows=text_regions.speech_rows(rgb,raw,vision.session,vision.vertical,report,'일본어')
        if rows:return vision._reading_order(rows)
    lines=segment(rgb)
    rows=[]
    for i,box in enumerate(lines):
        progress(f'내 PC에서 손글씨 읽는 중   {i+1} / {len(lines)}')
        x,y,r,b=box
        # Handwriting segmentation can mistake whole drawings for a line.
        # Do not ask the reader to invent a sentence over a textured scene.
        patch=rgb[y:b,x:r]
        if (r-x)>.6*pic.width and b-y>.15*pic.height:
            sample=cv.resize(patch,(96,48),interpolation=cv.INTER_AREA)
            hist=np.bincount((sample.reshape(-1,3).astype(int)//32)@np.array([64,8,1]))
            if np.sort(hist)[-3:].sum()<.60*hist.sum() and (np.ptp(sample,2)>40).mean()>.12:
                continue
        line=np.where(box.mask[:,:,None]>0,rgb[y:b,x:r],box.bg)
        text=local_engine.read_line(line,progress).strip()
        if (not text or '[UNK]' in text or not re.search('[ぁ-ヿ一-鿿]',text)
                or re.search(r'(.{2,6})\1{4,}',text)):
            continue
        rows.append([box,text,'일본어'])
    if not rows:
        raise ValueError('일본어 손글씨를 읽지 못했습니다. 가로로 쓴 글자가 잘 보이도록 한두 줄씩 캡처해 주세요.')
    return rows
