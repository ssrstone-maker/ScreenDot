"""Keep changes of ink colour inside one line of hand lettering."""
from PIL import Image
import cv2 as cv
import numpy as np
import re

def spans(mask,count):
    """Fit character cells with movable seams in the valleys between marks."""
    w=mask.shape[1]
    cost=mask.mean(0)
    pitch=w/count
    edges=[0]
    for i in range(1,count):
        cols=np.arange(round((i-.33)*pitch),round((i+.33)*pitch))
        if not len(cols):return []
        score=cost[cols]+.22*abs(cols-i*pitch)/pitch
        edges.append(int(cols[np.argmin(score)]))
    edges.append(w)
    return list(zip(edges,edges[1:]))

def paint(tile,a,ts):
    w,h=tile.size
    s=''.join(a['source'].split())
    t=''.join(a['ko'].split())
    if (not 3<=len(s)<=18 or not 3<=len(t)<=22 or h<45 or w*h>300000
            or not 2.4*h<w or not .56<w/(h*len(s))<1.22
            or not re.fullmatch('[ぁ-ヺ一-鿿々]+',s) or not re.fullmatch('[가-힣]+',t)):return
    # Segment the darker pigment from the paper using the dominant channel.
    rgb=np.asarray(tile)
    paper=np.percentile(rgb.reshape(-1,3),67,axis=0)
    channel=np.argmax(paper)
    if paper[channel]<175:return
    plane=rgb[:,:,channel]
    mark=(plane<.39*paper[channel])&(rgb.max(2)<177)
    flat=(np.max(abs(rgb-paper),2)<28).mean()>.57
    if not flat:mark&=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)<85
    if not .065<mark.mean()<.4:return
    cells=spans(mark,len(s))
    if not cells:return
    colors=[]
    for x,r in cells:
        marks=mark[:,x:r]
        if not .06<marks.mean()<.46 or np.ptp(np.nonzero(marks)[0])<.44*h:return
        samples=rgb[:,x:r][marks]
        c=np.median(samples,0)
        if (np.max(abs(samples-c),1)<40).mean()<.56:return
        colors.append(c)
    hues=np.array(colors)
    dark=hues.max(1)<55
    if not dark.any() or dark.all() or np.ptp(hues[~dark],0).max()>40:return
    pigment=np.median(hues[~dark],0)
    if np.ptp(pigment)<60 or np.ptp(hues,0).max()<73:return
    runs=np.cumsum(np.r_[0,np.diff(dark)!=0])
    if runs[-1]>2 or runs[-1]>=len(t):return
    # Align colour changes to actual Korean syllable boundaries.
    style=dict(a,ink='#101018',outline='',align='center',role='title',single_line=True)
    layer=ts.fit_layer(style,w,h)
    rgba=np.asarray(layer).copy()
    alphabet=spans(rgba[:,:,3]>66,len(t))
    if not alphabet:return
    first=np.r_[0,np.flatnonzero(np.diff(runs))+1,len(s)]
    cuts=[0]
    for j,k in enumerate(first[1:-1],1):
        cuts.append(max(cuts[-1]+1,min(len(t)-len(first)+1+j,round(k*len(t)/len(s)))))
    cuts.append(len(t))
    for j,(start,end) in enumerate(zip(cuts,cuts[1:])):
        fg=np.uint8(np.median(hues[runs==j],0))
        rgba[:,alphabet[start][0]:alphabet[end-1][1],:3]=fg
    # Exclude coloured artwork that is not one of the measured pigments.
    black=rgb.max(2)<102
    col=np.max(abs(rgb-pigment),axis=2)<61
    erase=cv.dilate(np.uint8(col|black),np.ones((5,5),np.uint8))
    if erase.mean()>.59:return
    if flat:
        fill=rgb.copy()
        # Leave independent warm-coloured artwork intact. Remove the
        # compression fringe only around confirmed pigment.
        close=cv.dilate(erase,np.ones((9,9),np.uint8))>0
        # Preserve the local gradient instead of filling with a single
        # colour measured over the entire line.
        near_bg=np.max(abs(rgb-paper),2)<102
        repair=close&(near_bg|col|black|(plane<.93*paper[channel]))
        fill=cv.inpaint(rgb,np.uint8(repair),4,cv.INPAINT_NS)
        restored=Image.fromarray(fill)
        if len(cuts)>2:
            h_limit=layer.height
            for j,(start,end) in enumerate(zip(cuts,cuts[1:])):
                left,right=cells[first[j]][0],cells[first[j+1]-1][1]
                ys=np.flatnonzero(mark[:,left:right].any(1))
                h_limit=min(h_limit,int((ys[-1]-ys[0]+1)*1.06))
            for j,(start,end) in enumerate(zip(cuts,cuts[1:])):
                left,right=cells[first[j]][0],cells[first[j+1]-1][1]
                ys=np.flatnonzero(mark[:,left:right].any(1))
                band=Image.fromarray(rgba[:,alphabet[start][0]:alphabet[end-1][1]])
                band.thumbnail((right-left,h_limit),Image.Resampling.LANCZOS)
                y=max(0,min(h-band.height,(int(ys[0])+int(ys[-1])-band.height)//2))
                restored.paste(band,((left+right-band.width)//2,y),band)
            return restored
    else:restored=Image.fromarray(cv.inpaint(rgb,erase,3,cv.INPAINT_NS))
    ts.paste_letters(restored,style,Image.fromarray(rgba))
    return restored
