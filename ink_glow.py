"""Transfer the core, bloom and alignment of display type from local colour samples."""
import cv2 as cv
import numpy as np
from PIL import Image
from print_geometry import place
from print_accents import expand
from ink_transfer import rim

def lettering(tile,text,family,draw):
    h,w=tile.shape[:2]
    if min(w,h)<14:return
    a=tile.astype('float32')
    white=a.min(2)>231
    spread=np.ptp(a,axis=2)
    vivid=spread>69
    deep=a.max(2)<135
    pale=a.min(2)>191
    words=text.split()
    if not vivid.any() or not words:return
    bright=white&(expand(vivid,3)>0)
    serif=family or 'Noto Serif KR'
    arr=Image.new('RGBA',(w,h))
    # Reversed characters frequently alternate between white and dark
    # centres where the background goes from dark to a white halo.
    if h>5*w and .09<bright.mean()<.26 and .33<vivid.mean()<.72 and .04<deep.mean()<.3:
        parts=np.array_split(a,8)
        colors=[]
        for piece in parts:
            v=piece[np.ptp(piece,2)>74]
            if len(v)<.055*piece.shape[0]*w:return
            colors.append(np.median(v,0))
        if np.ptp(colors,axis=0).max()<86:return
        chars=''.join(words)
        bounds=np.linspace(0,h,len(chars)+1).round().astype(int)
        for ch,t,b in zip(chars,bounds,bounds[1:]):
            if b-t<9:return
            region=a[t:b]
            light=(region.min(2)>170).mean()>.36 and np.percentile(region.max(2),8)<164
            color=colors[min(7,int((t+b)*4/h))]
            fg,bg=(color,[255]*3) if light else ([255]*3,color)
            run=draw(ch,(min(round(.91*w),b-t+4),b-t),fg,bg,None,serif,False,weight=690,outline=False,axis=True,fit=True)
            if not run:return
            place(arr,run,(0,t,w,b))
        # Leave the outer glow in place. Fill thin ink cores from nearby hues.
        return expand(white|(deep&(expand(white,4)>0)),2),arr,None
    # A light letter inside a disk must leave a margin to the disk edge.
    if 1.43*w<h<2.3*w and len(text)==2 and vivid.mean()>.57 and white.mean()>.14:
        field=np.median(a[vivid],0)
        if np.std(a[vivid],0).max()<50 and field.min()<42:
            mask=np.zeros((h,w),'uint8')
            for j,ch in enumerate(text):
                t,b=j*h//2,(j+1)*h//2
                run=draw(ch,(round(w*.72),round(.77*(b-t))),[255]*3,field,None,serif,False,weight=620,outline=False,fit=True)
                if not run:return
                place(arr,run,(0,t,w,b))
                yy,xx=np.ogrid[t:b,:w]
                inner=((xx-w*.5)**2+(yy-(t+b)*.5)**2)<(.415*w)**2
                mask[t:b]=inner&(a[t:b].min(2)>25)
            return mask,arr,field
    if w<1.6*h:return
    # Fine print is often spread out. Span the entire line, including its
    # copyright sign and the punctuation to the right of the last word.
    if h<=23 and w>7*h and pale.mean()>.46 and deep.mean()<.02 and .11<vivid.mean()<.48:
        color=np.percentile(a[vivid],9,axis=0)
        if color[2]>184 and color[0]<75:
            run=draw(text,(w,h),color,[255]*3,None,serif,False,weight=570,axis=False,outline=False,fit=True)
            if not run:return
            place(arr,run,(0,0,w,h))
            return expand(spread>56,1),rim(arr,1,[255]*3),None
    if h<34:return
    # On icy hues the strongest blue is often the halo around much
    # lighter lettering. Recover the varying height of each word.
    blue=(a[:,:,2]>213)&(a[:,:,0]<93)&(a[:,:,1]<175)
    yellow=(a[:,:,0]>200)&(a[:,:,1]>202)&(a[:,:,2]<170)
    # Brand followed by a short, differently keyed exclamation.
    warm=(a[:,:,0]>203)&(a[:,:,1]<67)&(a[:,:,2]<100)
    if warm.mean()>.052 and blue.mean()>.077 and yellow.mean()>.022 and w>5*h and text.endswith('!') and len(text)>4:
        cols=np.where(yellow)[1]
        cut=int(cols.min())
        if cut>.56*w and cols.max()>.87*w:
            stop=max(2,min(len(text)-2,round(cut*len(text)/w)))
            redend=np.where(warm)[1]
            first=max(1,round(stop*np.percentile(redend,97)/cut))
            for start,end,token,core,edge in [(0,round(first*cut/stop),text[:first],warm,[255]*3),(round(first*cut/stop),cut,text[first:stop],blue,[255]*3),(cut,w,text[stop:],yellow,np.median(a[blue],0))]:
                if not token:return
                color=np.median(a[core],0)
                part=draw(token,(end-start,h-3),color,edge,None,family or ('Black Han Sans' if end<=cut else 'Noto Serif KR'),False,weight=870,fit=True,axis=False,outline=False)
                if not part:return
                sub=Image.new('RGBA',(w,h))
                place(sub,part,(start,0,end,h))
                arr.alpha_composite(rim(sub,3,edge,2.5 if end==w else 0))
            return expand(warm|blue|yellow,3),arr,None
    # A primary-colour mark with a white outline on a solid saturated flag.
    if w>4*h and warm.mean()>.4 and blue.mean()>.024 and white.mean()>.13 and 3<=len(text.split()[0])<=10 and len(words)==2:
        bg=np.median(a[warm],0)
        second=np.median(a[blue],0)
        support=(np.max(abs(a-bg),2)<25)
        if min(support[0].mean(),support[-1].mean())>.53:
            brand,tail=words
            end=round(w*.68)
            half=round(end*.43)
            for l,r,word,fg in [(0,half,brand[:len(brand)//2],np.array([bg[0],0,bg[2]])),(half,end,brand[len(brand)//2:],second),(end,w,tail,[255]*3)]:
                part=draw(word,(r-l,round(.82*h)),fg,bg,None,family or 'Black Han Sans',False,fit=True,outline=False,axis=False)
                if not part:return
                sub=Image.new('RGBA',(w,h))
                place(sub,part,(l,0,r,h))
                arr.alpha_composite(rim(sub,2,[255]*3) if l<end else sub)
            return expand(~support,1),arr,tuple(bg)
    if blue.mean()>.15 and deep.mean()<.011 and (yellow.mean()>.015 or white.mean()>.1) and w>=2.4*h:
        field=np.percentile(a[blue],24,axis=0)
        lit=(white|yellow)&(expand(blue,4)>0)
        if lit.mean()>.058 and blue.mean()<.65 and np.median(a[:,:,2])>209:
            tokens=words if len(words)>1 else list(text)
            spans=np.rint(np.cumsum([0]+list(map(len,tokens)))*w/sum(map(len,tokens))).astype(int)
            for token,l,r in zip(tokens,spans,spans[1:]):
                patch=lit[:,l:r]
                ys=np.flatnonzero(patch.mean(1)>.058)
                if not len(ys) or r-l<9:return
                ht=int(np.clip(np.ptp(ys)+2,.43*h,.86*h))
                if (yellow[:,l:r]&patch).sum()>.32*patch.sum():
                    fg=np.median(a[:,l:r][yellow[:,l:r]],0)
                else:fg=[255]*3
                run=draw(token,(r-l,ht),fg,field,None,serif,False,weight=620,outline=False,fit=True,axis=False)
                if not run:return
                mid=int(np.clip(np.median(ys),.48*h,h-ht*.5))
                if l==0 and yellow.mean() and r-l<h*1.35:
                    place(arr,run,(l+round(.13*h),0,r+round(.05*h),2*mid))
                else:place(arr,run,(l,0,r,2*mid))
            mask=expand(blue|lit|yellow|((a[:,:,1]>189)&(a[:,:,0]>163)&(a[:,:,2]<138)),3)
            # Do not draw an old detached ascender back from its unmasked
            # top when interpolating a pale strip.
            key=(a[:,:,1]>185)&(a[:,:,0]>153)&(a[:,:,2]<174)
            mask|=expand(key,3)
            return mask,rim(arr,max(2,round(.055*h)),field,.038*h),None
    # Retain a rising baseline and staggered word heights when the
    # coloured stroke centroids jump between two rows.
    hue=(spread>143)&(a.max(2)>198)
    if h>85 and 2.45*h<w<5.2*h and len(words)>=2 and .078<hue.mean()<.235 and pale.mean()>.44:
        color=np.median(a[hue],0)
        core=np.max(abs(a-color),axis=2)<55
        if core.sum()<.69*hue.sum():return
        medians=[np.median(np.where(seg)[0]) if seg.any() else -1 for seg in np.array_split(core,10,1)]
        j=int(np.argmax(np.diff(medians)))+1
        if 2<=j<=8 and min(medians)>0 and max(np.diff(medians))>.18*h:
            split=round(j*w/10)
            full=''.join(words)
            if len(full)<4:return
            cuts=[len(''.join(words[:k])) for k in range(1,len(words))]
            cut=min((k for k in cuts if 2<=k<=len(full)-2),key=lambda k:abs(k/len(full)-split/w),default=max(2,min(len(full)-2,round(len(full)*split/w))))
            split=round(w*cut/len(full))
            top,bottom=full[:cut],full[cut:]
            for token,l,r,t,b in [(top,0,split,0,round(.62*h)),(bottom,split,w,round(.23*h),h)]:
                run=draw(token,(r-l,round(.77*(b-t))),color,[255]*3,None,serif,False,weight=680,outline=False,fit=True,axis=False)
                if not run:return
                place(arr,run.rotate(9,Image.Resampling.BICUBIC,expand=True),(l,t,r,b))
            return expand(core,3),rim(arr,1,[255]*3,.75),None
    # Pale paper with alternating white centres and solid terminal marks.
    if .2<vivid.mean()<.42 and pale.mean()>.53 and .06<bright.mean()<.22 and deep.mean()<.03:
        color=np.median(a[vivid],0)
        if color.min()<100 or color.max()<225 or np.max(np.std(a[vivid],0))>50:return
        dark=deep.mean()>.003
        core=(spread>32)|deep
        bg=np.median(a[~core],0)
        tail=np.flatnonzero(deep.mean(0)>.03)
        end=round(.81*w) if dark and len(tail) and tail[0]>.70*w else w
        if len(text)<2:return
        run=draw(text if end==w else text[:-1],(end,round(h*.83)),[255]*3,color,None,serif,False,weight=550,outline=False,axis=False,fit=True)
        if not run:return
        place(arr,run,(0,0,end,h))
        arr=rim(arr,round(.077*h),color,max(2,.059*h))
        if end<w:
            ink=np.median(a[deep],0)
            endrun=draw(text[-1],(w-end,round(.41*h)),ink,bg,None,serif,False,weight=550,outline=False,axis=False,fit=True)
            if not endrun:return
            place(arr,endrun,(end,round(.18*h),w,h))
        return expand(core,2),arr,bg
    if h>90 and .08<vivid.mean()<.2 and .01<deep.mean()<.095 and pale.mean()>.72 and 3<=len(''.join(words))<=8:
        color=np.median(a[vivid],0)
        if color.min()>122 or color.max()<210:return
        # Dense coloured capitals interleaved with smaller dark kana.
        if np.where(deep)[1].min()<.12*w or np.where(deep)[1].max()<.84*w:return
        chars=''.join(words)
        large=np.arange(len(chars))%2==0
        edges=np.rint(np.cumsum([0]+[1. if v else .55 for v in large])*w/(large.sum()+.55*(~large).sum())).astype(int)
        bg=np.median(a[pale],0)
        for c,big,l,r in zip(chars,large,edges,edges[1:]):
            fg=color if big else np.median(a[deep],0)
            run=draw(c,(r-l,round(h*(.83 if big else .39))),fg,bg,None,serif,False,weight=530,outline=False,axis=False,fit=True)
            if not run:return
            place(arr,run,(l,0 if big else round(.16*h),r,h))
        return expand(a.min(2)<211,2),arr,bg
    # Thick saturated ink in a continuous pale keyline. Vary the colour
    # along the advance, never use the foreground as the backing.
    saturated=spread>125
    if .43<saturated.mean()<.76 and white.mean()>.12 and h>70 and deep.mean()<.03:
        parts=np.array_split(a,6,1)
        colors=[]
        for p in parts:
            pts=p[np.ptp(p,2)>125]
            if len(pts)<.25*p.shape[0]*p.shape[1]:return
            colors.append(np.median(pts,0))
        if np.max(np.ptp(colors,axis=0))<96:return
        run=draw(text,(w,h),[255]*3,[0]*3,None,family or 'Jua',False,weight=925,fit=True,axis=False,outline=False)
        if not run:return
        new=np.array(run)
        new[:,:,:3]=cv.resize(np.array(colors)[None,:,:],(run.width,1),interpolation=cv.INTER_NEAREST)
        place(arr,Image.fromarray(new),(0,0,w,h))
        return expand(saturated,round(.057*h)),rim(arr,round(.035*h),[255]*3),np.full(3,255)
