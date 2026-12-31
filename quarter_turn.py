"""Work in upright coordinates when the entire printed page is on its side."""
from PIL import Image
import numpy as np
import re

def rotate(pic,direction):
    return pic.transpose(Image.Transpose.ROTATE_90 if direction>0 else Image.Transpose.ROTATE_270)

def turn(box,size,direction):
    x,y,r,b=box
    w,h=size
    return (y,w-r,b,w-x) if direction>0 else (h-b,x,h-y,r)

def evidence(pic,boxes,read,cancel):
    tall=[q for q in boxes if 0<=q[0]<q[2]<=pic.width and 0<=q[1]<q[3]<=pic.height
          and 4*(q[2]-q[0])<q[3]-q[1]<=8192 and 8<=q[2]-q[0]<=160]
    if len(tall)<4:return 0
    signs={1:[], -1:[]}
    for q in sorted(tall,key=lambda p:(p[3]-p[1])*(p[2]-p[0]),reverse=True)[:9]:
        if cancel():return 0
        crop=np.asarray(pic.crop(q))
        for k,values in signs.items():
            word,score=read(np.rot90(crop,k),'japan')
            if score<.935 or len(re.findall('[ぁ-ヺ一-鿿]',word))<5:continue
            if not re.search('[ぁ-ゖァ-ヺ]',word):continue
            if all(abs(q[0]-x)>.75*(q[2]-q[0]) for x in values):
                values.append(q[0])
    for k,values in signs.items():
        if len(values)>=2 and not signs[-k]:return k
    return 0

def page_direction(pic,regions):
    if not regions or min(pic.size)<240 or pic.width*pic.height>12000000:return 0
    tilted=[a for a in regions if a.get('auto_margin') and abs(a['angle'])>=55]
    if len(tilted)<4 or len(tilted)<.75*len(regions):return 0
    boxes=[a['box'] for a in tilted if not a['vertical']]
    if sum(b-y>2.5*(r-x) for x,y,r,b in boxes)<.6*len(tilted):return 0
    import vision
    if not (vision.OCR/'japan_PP-OCRv4_rec_infer.onnx').is_file():return 0
    try:
        import poster_map
        direction=evidence(pic,boxes,vision.read,lambda:False)
        if direction:return direction
        detected=poster_map.detect(pic,vertical_boxes=True)
        return evidence(pic,detected,vision.read,lambda:False)
    except Exception:
        # Optional detector and recognizer may not be installed in API mode.
        return 0

def regions_up(regions,size,k):
    out=[]
    for a in regions:
        angle=a['angle']
        b=turn(a['box'],size,k)
        if 55<=abs(angle)<=60:angle=0
        else:angle=(angle-k*90+90)%180-90
        out.append(dict(a,box=b,angle=angle))
    return out
