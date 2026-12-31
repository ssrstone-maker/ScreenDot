"""No recognition or model required. Varied layouts with independently known ink bounds."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw
import cv2 as cv
import numpy as np
import composite as c, print_layout as pl, lettering as lt
from text_regions import Speech, distance

def painted(im,bg):
    return (distance(np.asarray(im),bg)>80).astype(np.uint8)

def vertical():
    for i,(style,weight,source,target,size) in enumerate((
        ('Noto Serif KR',700,'風の記憶','바람 기억',36),
        (lt.SANS,400,'春夏秋冬','봄여름밤',26),
        ('Noto Serif KR',400,'文化祭開催中','문화 축제 개막',55),
        (lt.SANS,900,'星空旅行','별빛여행',43))):
        fg,bg=((251,231,174),(22,18,47)) if i%2 else ((24,31,57),(238,235,247))
        face=lt.face(size,lt.choose(style,weight,source))
        pitch=size+3
        p=Image.new('RGB',(350,470),bg)
        pen=ImageDraw.Draw(p)
        for j,s in enumerate(source):
            pen.text((40+i*75,40+j*pitch),s,font=face,anchor='mm',fill=fg)
        ink=painted(p,bg)
        x,y,w,h=cv.boundingRect(ink)
        rect=x-2,y-2,x+w+2,y+h+2
        mask=cv.dilate(ink,np.ones((5,5),np.uint8))[y-2:y+h+2,x-2:x+w+2]
        box=Speech(rect,mask,np.array(bg,np.uint8),pitch)
        # Match the compositor's 50% ink core. The wider cleanup mask also
        # contains antialiased edges which must not count towards font weight.
        core=(distance(np.asarray(p),bg)>=np.max(np.abs(np.array(fg)-bg))*.5).astype(np.uint8)
        info=pl.columns(core,source,pitch)
        assert info and len(info[0])==1
        spec=pl.column_face(core,info,target,None)
        print(source,spec[::2])
        # Same exact source ink on an open background should flow horizontally.
        open_page=c.render(p,[(box,source,'일본어')],[target],0)
        _,_,ow,oh=cv.boundingRect(painted(open_page,bg))
        assert ow>1.32*w and oh<.86*h,(ow,oh,w,h)
        for offset in (x-4,x+w+3):
            pen.line((offset,y-6,offset,y+h+5),fill=fg,width=1)
        assert spec[0]==style and abs(spec[2]-weight)<=150
        assert pl.column_face(core,info,target,'Gowun Batang')[0]=='Gowun Batang'
        for mode in (0,1,2,3):
            for scale in (1,2):
                out=c.render(p,[(box,source,'일본어')],[target],mode,scale)
                cut=out.crop((x*scale,0,(x+w)*scale,out.height))
                a,b,u,v=np.array(cv.boundingRect(painted(cut,bg)))/scale
                a+=x
                assert abs(x+w/2-a-u/2)<2 and abs(y+h/2-b-v/2)<4,(a,b,u,v)
                assert w*.72<=u<=w+1 and h*.88<=v<=h+1,(u,v,w,h)
                assert np.sum((distance(np.asarray(out),fg)<14))>40
    print('PASS vertical bounds, faces, weights, colours, font override, 4 modes x 2 scales')

def horizontal():
    for edge in ('left','right','center'):
        rows=[]
        p=Image.new('RGB',(600,190),'white')
        for i,s in enumerate(('Morning newspaper','Local news')):
            face=lt.face(34,lt.choose('Noto Serif KR',600,s))
            glyph=pl.glyph(s,face)
            x={'left':40,'right':555-glyph.width,'center':300-glyph.width//2}[edge]
            y=28+i*58
            p.paste('black',(x,y,x+glyph.width,y+glyph.height),glyph)
            rows.append(((x-5,y-5,x+glyph.width+5,y+glyph.height+5),s,'영어'))
        for scale in (1,2):
            pic=c.render(p,rows,['조간','소식'],0,scale)
            centers=[]
            for box,_,_ in rows:
                l,t,r,d=(np.array(box)*scale).tolist()
                a,b,u,v=cv.boundingRect(painted(pic.crop((l,t,r,d)),(255,255,255)))
                assert abs(v/scale-(box[3]-box[1]-10))<3
                centers.append((l+a+u*{'left':0,'right':1,'center':.5}[edge])/scale)
            assert abs(centers[0]-centers[1])<2,(edge,centers)
    print('PASS left, right and centre groups, 2 scales')

if __name__=='__main__':
    vertical()
    horizontal()
