"""Regression tests for dense vertical credits using artificial, non-poster inputs."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw,ImageChops
import api_typeset as ts
import credit_grid as grid
import ink_stock
import lens
import print_proof
import poster_map as pm

def sample():
    pic=Image.new('RGB',(430,580),(48,158,215))
    draw=ImageDraw.Draw(pic)
    boxes=[]
    for y in (24,166,308):
        for x in range(32,278,24):
            boxes.append((x,y,x+16,y+99))
            for k in range(7):
                draw.rectangle((x+3,y+14*k,x+12,y+14*k+9),fill='#201e1b')
            draw.line((x+19,y,x+19,y+100),fill='#141414')
    return pic,boxes

def columns():
    pic,boxes=sample()
    groups=grid.grids(pic,boxes)
    assert [len(g) for g in groups]==[11,11,11]
    assert not grid.grids(Image.new('RGB',pic.size,'white'),boxes)
    words=['受付','展示','撮影']
    with patch.object(grid.local_engine,'chat',return_value='\n'.join(words)):
        assert [s for q,s in grid.montage(pic,groups[0][:3],print)]==words[::-1]
    with patch.object(grid.local_engine,'chat',return_value='展示'):
        assert not grid.montage(pic,groups[0][:3],print)
    with patch.object(pm.vision,'_detections',return_value=boxes*2):
        assert len(pm.detect(pic,vertical_boxes=True))==66
        assert not pm.detect(pic)
    rows=[(q,'展示案内','일본어') for q in boxes]
    with patch.object(pm,'detect',return_value=boxes),patch.object(grid.local_engine,'pen_available',return_value=True), \
         patch.object(pm,'crop_read',return_value='展示案内'), \
         patch.object(grid,'montage',side_effect=lambda im,items,p:[(q,'展示案内') for q in items]):
        assert len(print_proof.audit(pic,[],print))==33
        assert len(print_proof.audit(pic,rows+rows,print))==33

def restore():
    pic,boxes=sample()
    import local_finish
    rows=[]
    for rect in boxes:
        box=pm.PrintBox(rect)
        box.credit=True
        rows.append((box,'日本語','일본어'))
    damaged=pic.copy()
    ImageDraw.Draw(damaged).rectangle((299,22,309,160),fill='white')
    restored=local_finish.finish(pic,damaged,rows,['안내문']*len(rows),range(len(rows)),[])
    assert restored.getpixel((304,120))==pic.getpixel((304,120))
    assert ImageChops.difference(restored,pic).getbbox()
    artwork=pic.copy()
    ImageDraw.Draw(artwork).ellipse((15,414,264,556),fill='#141414')
    new=local_finish.finish(artwork,damaged.copy(),rows,['안내문']*len(rows),range(len(rows)),[])
    assert not ImageChops.difference(new,artwork).crop((15,414,265,557)).getbbox()
    regions=[]
    for x,y,r,b in boxes:
        for rect,ko in (((x,y,r,y+35),'감독'),((x,y+36,r,b),'김하늘')):
            a=ts.local_region(len(regions),rect,'日本語',ko,'')
            regions.append(dict(a,ink='#201E1B',auto_margin=True))
    original=[a.copy() for a in regions]
    panels=list(grid.panels(pic,regions,[],set()))
    assert len(panels)==33
    assert set(i for ids,*_ in panels for i in ids)==set(range(66))
    for ids,rect,panel,box,style in panels:
        assert style['ko']=='감독 김하늘'
        assert panel.getpixel((panel.width//2,panel.height//2))[2]>180
    protect=boxes[2]
    out,issues=ts.compose(pic,regions,[protect],scale=2)
    assert not issues and out.size==(pic.width*2,pic.height*2)
    region=tuple(v*2 for v in protect)
    assert not ImageChops.difference(out.crop(region),pic.crop(protect).resize(out.crop(region).size)).getbbox()
    out,issues=ts.compose(pic,original,[])
    assert not issues
    for x,y,r,b in boxes:
        assert ImageChops.difference(out.crop((x,y,r,b)),pic.crop((x,y,r,b))).getbbox()
        assert out.getpixel((x+19,y+24))==pic.getpixel((x+19,y+24))

def edge():
    im=Image.new('RGB',(460,600),'white')
    d=ImageDraw.Draw(im)
    d.ellipse((9,9,35,35),outline='black',width=2)
    for y in (14,23):d.rectangle((19,y,25,y+6),fill='black')
    with patch.object(pm,'crop_read',side_effect=['展示','撮影']):
        assert not grid.imprints(im,[],print)
    with patch.object(pm,'crop_read',return_value='展示'):
        q,s,_=grid.imprints(im,[],print)[0]
    style=ts.local_region(0,q,s,'전시','')
    out=grid.stamp(im,q.imprint,style,ts.fit_layer,ts.paste_letters)
    assert out and out.getpixel((out.width//2,0))==im.crop(q.imprint).getpixel((out.width//2,0))
    rgb=np.zeros((101,145,3),np.float32)
    rgb[:,:,1]=np.arange(101)[:,None]*2
    mask=np.zeros((101,145),bool)
    mask[32:65,50:82]=True
    damaged=rgb.copy()
    damaged[mask]=255
    out=np.asarray(ink_stock.bridge(damaged,mask))
    assert np.array_equal(out[~mask],rgb[~mask])
    assert np.mean(abs(out[mask]-rgb[mask]))<5

if __name__=='__main__':
    app=lens.app()
    columns()
    restore()
    edge()
    print('PASS vertical layout, grid OCR, unmatched runs, protected graphics, two readings, graded ink')
