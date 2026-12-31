"""Offline checks for sliced OCR, tilted type and constrained restoration."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
import numpy as np
import print_gaps as gaps
import api_typeset as ts
import pc_specs
import surface

def test():
    pic=Image.new('RGB',(501,401),'white')
    with patch.object(gaps.pm,'detect',return_value=[(0,1,44,12),(12,16,57,29),(280,150,301,165)]):
        parts=list(gaps.slices(pic,lambda:False))
        assert parts.count((0,1,44,12))==1 and (212,176,257,189) in parts
        assert (480,310,501,325) in parts and (280,150,301,165) not in parts
        assert not list(gaps.slices(pic,lambda:True))

    q=(40,25,145,44)
    draw=ImageDraw.Draw(pic)
    for x in range(41,140,8):draw.rectangle((x,28,x+3,41),fill='#222222')
    assert not gaps.independent(q,[(44,26,141,42)])
    columns=[(x,22,x+14,80) for x in (42,65,89,112)]
    assert gaps.column_banks(columns)
    assert not list(gaps.strips(pic,columns,columns+[q]))
    original=pic.crop(q)
    pic.paste(original,(270,25))
    assert list(gaps.copies(pic,[(q,'日本語')],lambda:False))==[(0,(270,25,375,44))]
    assert not list(gaps.copies(pic,[(q,'日本語')],lambda:True))
    draw.rectangle((300,26,349,43),fill='white')
    assert not list(gaps.copies(pic,[(q,'日本語')],lambda:False))
    with patch.object(gaps,'available',return_value=True),patch.object(gaps,'slices',return_value=[q]), \
         patch.object(gaps.pm,'detect',return_value=[q]),patch.object(gaps,'read_pair') as read:
        assert not list(gaps.inspect(pic,[],lambda:True))
        read.assert_not_called()
        read.return_value=[('特別上映会',.93),('特別上映会',.94)]
        assert list(gaps.inspect(pic,[],lambda:False))==[(q,'特別上映会')]
        assert not list(gaps.inspect(pic,[q],lambda:False))
        read.return_value=[('人間',.97),('収録案内会',.94)]
        assert not list(gaps.inspect(pic,[],lambda:False))
        read.return_value=[('2027',.96),('2027',.99)]
        assert not list(gaps.inspect(pic,[],lambda:False))

    band=Image.new('RGB',(98,52),'#685786')
    draw=ImageDraw.Draw(band)
    for i in range(6):
        x=4+15*i;y=3+i*6
        draw.rectangle((x,y,x+7,y+11),fill='white')
    a=ts.local_region(0,(0,0,*band.size),'期間限定','기간 한정','')
    a.update(auto_margin=True,vertical=True,angle=-60,ink='#FFFFFF')
    style=ts.inspect_layout(band,a)
    assert 16<style['angle']<26 and not style['vertical']
    assert ts.inspect_layout(band,dict(a,auto_margin=False))['angle']==-60
    assert np.asarray(ts.clean(band,style,None)).min(2).max()<190
    paper=Image.new('RGB',(140,64),'#39ced7')
    pen=ImageDraw.Draw(paper)
    pen.rectangle((80,0,95,41),fill='#ffe1e7')
    pen.rectangle((47,26,50,39),fill='white')
    art=ts.crossing_art(paper,(0,24,140,41),dict(a,vertical=False,angle=0))
    assert art.getpixel((86,9)) and not art.getpixel((49,9))
    card=Image.new('RGB',(120,62),'white')
    ImageDraw.Draw(card).rectangle((0,38,119,61),fill='#893719')
    tag=dict(a,ink='#444444',role='caption',angle=0,vertical=False,box=(30,30,80,40))
    assert ts.caption_bounds(card,(27,27,83,43),tag)==(27,27,83,38)
    assert ts.caption_bounds(card,(27,27,83,43),dict(tag,auto_margin=False))==(27,27,83,43)

    import paper_layout
    balloons=Image.new('RGB',(360,180),'#555555')
    pen=ImageDraw.Draw(balloons)
    boxes=[(108,51,143,124),(199,51,234,124)]
    for x in (75,158):pen.ellipse((x,20,x+112,157),fill='white')
    for x,y,r,b in boxes:
        for t in range(y,b,16):pen.rectangle((x,t,r,t+4),fill='black')
    lines=[dict(tag,role='dialogue',box=q,ko=s) for q,s in zip(boxes,['먼저','다음'])]
    drawn=[]
    def measure(style,w,h):
        drawn.append(style['ko'])
        return Image.new('RGBA',(6,6),'black')
    patches=paper_layout.plan(balloons,lines,[],measure)
    assert len(patches)==1 and drawn==['먼저','다음']
    restore=surface.TextureRepair(pic)
    restore.remaining=2
    mask=np.zeros((70,100),np.uint8)
    mask[14:55,30:70]=255
    base=np.full((70,100,3),100,np.uint8)
    with patch.object(pc_specs,'machine'),patch.object(pc_specs,'advice',return_value=''), \
         patch.object(surface,'neural',side_effect=lambda rgb,m:np.full_like(rgb,122)) as model:
        result=restore.apply((0,0,100,70),mask,base)
        assert np.array_equal(result[mask==0],base[mask==0])
        assert result[30,50,0]==122 and model.call_count==1
        model.side_effect=RuntimeError('unavailable')
        assert np.array_equal(restore.apply((0,0,100,70),mask,base),base)
        assert restore.remaining==0

if __name__=='__main__':
    test()
    print('Sliced OCR and texture tests passed')
