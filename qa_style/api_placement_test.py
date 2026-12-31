"""Exercise paid typesetting without sending screenshots or charging a key."""
import os, sys
from pathlib import Path
from itertools import permutations
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lens
import api_typeset as ts
from PIL import Image, ImageChops, ImageDraw

app=lens.app()

def item(i,box,text,ink='#222222',**opts):
    return dict(ts.local_region(i,box,'案内',text,''),ink=ink,**opts)

def check(pic,items,protected=()):
    baseline=None
    original=pic.tobytes()
    for order in permutations(items):
        out,issues=ts.compose(pic,order,protected)
        assert not issues,issues
        assert out.size==pic.size and out.tobytes()!=original
        assert pic.tobytes()==original
        if baseline is None:baseline=out.tobytes()
        assert out.tobytes()==baseline
        for box in protected:
            assert pic.crop(box).tobytes()==out.crop(box).tobytes()
    return out

pic=Image.new('RGB',(470,160),'#FFFDF9')
pen=ImageDraw.Draw(pic)
pen.rectangle((295,8,445,70),fill='#AA2028')
pen.text((307,16),'NOTICE',font=ts.face(25,True),fill='white')
pen.text((14,36),'SHORT',font=ts.face(24,True),fill='#369870')
pen.text((14,83),'A MUCH LONGER SECOND LINE',font=ts.face(24,True),fill='#369870')
title=item(20,(10,33,408,118),'작은 제목\n두 번째 긴 안내 문구','#369870',align='left',auto_margin=True)
label=item(19,(303,12,434,60),'안내','#FFFFFF',auto_margin=True)
parts=ts.line_slots(pic.crop(title['box']),title,title['box'])
assert [style['ko'] for _,style in parts]==title['ko'].splitlines()
assert all(not ts.overlap(box,label['box']) for box,_ in parts)
out=check(pic,[title,label])
for box in [label['box']]+[box for box,_ in parts]:
    assert ImageChops.difference(pic.crop(box),out.crop(box)).getbbox()
    assert len(out.crop(box).getcolors(100000))>2
check(pic,[title],[label['box']])
print('PASS unequal line widths, overlapping inset, reversed order, protected pixels')

pic=Image.new('RGB',(300,160),'white')
pen=ImageDraw.Draw(pic)
pen.text((28,35),'ABCDE',font=ts.face(27,False),fill='#222222')
shared=(20,20,280,140)
entries=[item(i,shared,ko) for i,ko in enumerate(['아침','점심','저녁'])]
out=check(pic,entries)
for box in [(20,20,280,50),(20,50,280,80),(20,80,280,140)]:
    assert min(out.crop(box).getextrema()[0])<90
out=check(pic,[item(3,shared,'안녕하세요')],[shared])
assert ImageChops.difference(pic,out).getbbox()
out=check(pic,[item(4,(281,141,283,143),'참고')])
assert ImageChops.difference(pic,out).getbbox()
layer=ts.fit_layer(item(5,shared,'마지막까지 온전히 표시할 문장'),49,12)
assert layer.width<=49 and layer.height<=12 and layer.getbbox()
print('PASS coincident boxes, full protection of source, tiny box, scaled lettering')

with patch.object(ts,'clean',side_effect=ValueError('uncertain')):
    out=check(pic,entries[:2])
    for box in [(20,20,280,80),(20,80,280,140)]:
        assert ImageChops.difference(pic.crop(box),out.crop(box)).getbbox()
    assert all('원문 잔류' in a['placement_note'] for a in entries[:2])
broken=item(6,shared,'未翻訳')
assert 0 in ts.compose(pic,[broken],[])[1]
assert 'No overlapping boxes' not in ts.RULES
print('PASS uncertain masks, true translation errors stay visible')
