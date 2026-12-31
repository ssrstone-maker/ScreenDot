"""Check independent source pixels, not just a successful drawing API call."""
import sys,io
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import composite as c
from text_regions import distance

def source_size(n):
    return ImageFont.truetype('C:/Windows/Fonts/YuGothM.ttc',n)

def stacked():
    cases=0
    for kind in ('ellipse','rounded_rectangle'):
        for scale in (1,2):
            for bg,fg in [((36,24,64),(243,246,255)),((236,206,159),(48,31,20))]:
                p=Image.new('RGB',(410,320),fg)
                pen=ImageDraw.Draw(p)
                getattr(pen,kind)((99,75,260,236),fill=bg)
                plane=np.asarray(p).copy()
                rows=[]
                for j,s in enumerate(('店頭','限定品')):
                    pen.text((179,136+44*j),s,font=source_size(32),anchor='mm',fill=fg)
                    box=(112,81+48*j,246,176+50*j)
                    rows.append((box,s,'일본어'))
                source=np.asarray(p)
                un=[]
                out=c.render(p,rows,['매장','한정품'],1,scale=scale,unplaced=un)
                assert not un,(kind,scale,bg,un)
                changed=np.any(np.asarray(out)!=np.asarray(p.resize(out.size,Image.Resampling.LANCZOS)),2)
                for y in (136,180):
                    assert changed[(y-16)*scale:(y+16)*scale].sum()>280*scale**2
                assert not changed[np.repeat(np.repeat(np.all(plane!=bg,2),scale,0),scale,1)].any()
                cases+=1
    print('PASS stacked overlap/outline cases',cases)

def list_and_edges():
    cases=0
    for n in (18,27,39):
        for bg,fg in [((182,210,216),(28,42,59)),((37,41,59),(255,240,194))]:
            p=Image.new('RGB',(780,6*n+50),bg)
            d=ImageDraw.Draw(p)
            rows=[]
            for j,s in enumerate(('音楽の時間','新しいお知らせ','体育館','秋の文化祭へようこそ')):
                y=n+round(1.4*n*j)
                d.text((80,y),s,fill=fg,font=source_size(n),anchor='lm')
                section=np.asarray(p)[y-n//2:y+n//2+3]
                x,v,w,h=cv.boundingRect((distance(section,bg)>34).astype('uint8'))
                top=y-n//2+v
                rows.append(((x-2,top,x+w+2,top+h+1),s,'일본어'))
            d.line((50,0,50,p.height-1),fill=fg,width=3)
            buff=io.BytesIO()
            p.save(buff,'JPEG',quality=93)
            p=Image.open(buff).convert('RGB')
            tr=['음악','공지','실내 체육관','축제']
            un=[]
            with patch.object(c,'_letterband',wraps=c._letterband) as band:
                out=np.asarray(c.render(p,rows,tr,1,unplaced=un))
                assert not un
                specs=[r.args[1] for r in band.call_args_list]
                assert len(set(specs))==1 and len(specs)==len(rows),specs
            assert np.array_equal(out[:,:65],np.asarray(p)[:,:65])
            for j,(box,s,lang) in enumerate(rows):
                x,y,r,b=box
                if j==2:continue
                # Translating to a short phrase leaves the right end blank.
                assert (distance(out[y:b,x+3*n:r],bg)>38).sum()==0,(n,bg,j)
            cases+=1
    print('PASS clipped ascenders, thin strokes and list spacing',cases)

if __name__=='__main__':
    stacked()
    list_and_edges()
