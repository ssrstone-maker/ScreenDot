"""Structural invariants. Synthetic coordinates and text, no runtime model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from collections import Counter
from unittest.mock import patch
from PIL import Image,ImageDraw,ImageChops
import form_text as ft,form_paint as fp
votes=Counter({'防御Lv.':2,'★9英雄':2,'★8英雄':2,'★1、★2装備':2})
assert ft.vote('防御L。',votes)=='防御Lv.'
assert ft.vote('大9英雄',votes)=='★9英雄'
assert ft.vote('78英雄',votes)=='★8英雄'
assert ft.vote('大1、大2装備',votes)=='★1、★2装備'
assert ft.vote('大6英雄',votes)=='大6英雄'
assert ft.vote('URL',votes)=='URL'
assert ft.vote('一般',votes)=='一般'
for offset in (11,89,237):
    def row(x,y,w,s):
        return ((x+offset,y,x+w+offset,y+30),s,'일본어')
    left=row(0,25,106,'1枚につき')
    right=row(160,25,128,'最大30個')
    whole=row(0,25,288,'1枚につき 🔷 最大30個')
    det=[left[:2],right[:2]]
    assert ft.cells([whole],votes,det)==[left,right]
    assert ft.cells([whole,left,right],votes,det)==[left,right]
    other=row(0,25,288,'1枚につき 最大35個')
    assert ft.cells([other],votes,det)==[other]
    line=row(40,101,215,'次のイベント情報')
    ghost=row(31,49,215,line[1])
    obs=[dict(box=ghost[0],stages=['layout'])]
    assert ft.located([ghost,line],obs,[line[:2]])==[line]
    assert ft.located([ghost],obs,[line[:2]])==[line]
    assert ft.located([ghost,line],obs,[line[:2],ghost[:2]])==[ghost,line]
    for bg,fg in [('#255172','white'),('white','#8d2050')]:
        im=Image.new('RGB',(550,173),bg)
        d=ImageDraw.Draw(im)
        for q,s,l in (left,right):
            for x in range(q[0]+5,q[2]-10,14):
                d.rectangle((x,31,x+6,48),fill=fg)
        icon=(offset+107,24,offset+159,53)
        d.ellipse(icon,fill='orange',outline='green')
        d.line((offset,54,offset+288,54),fill=fg)
        patches=fp.plan(im,[left,right],['장당','최대 30개'],None)
        assert set(patches)=={0,1}
        assert not fp.plan(im,[left,right],['',''],None)
        out=im.copy()
        fp.apply(out,patches,[])
        diff=ImageChops.difference(im,out)
        assert not diff.crop(icon).getbbox()
        assert not diff.crop((offset,54,offset+289,55)).getbbox()
        assert all(diff.crop(q).getbbox() for q,s,l in [left,right])
rows=[((10,y,100,y+16),s,'일본어') for y,s in enumerate(['防御Lv.','★9英雄','★8英雄','1枚につき','最大80個'])]
with patch('local_engine.available',return_value=False):
    tr=['방어 L','대 9 영웅','사용자 입력','한 장','최대 80 개']
    ft.polish(rows,tr,[0,1,3,4],{},print)
    assert tr==['방어 Lv.','★9 영웅','사용자 입력','1장당','최대 80개'],tr
    tr[0]='직접 지정'
    ft.polish(rows,tr,[0],{'防御':'직접 지정'},print)
    assert tr[0]=='직접 지정'
print('table cell tests passed')

# A large adjacent price overlaps the OCR padding in X, but should not
# truncate either line vertically or capture the neighbour's strokes.
other=[((200,35,490,205),'40円値引き','일본어'),
       ((8,58,211,110),'お知らせ','일본어'),
       ((8,105,211,175),'対象商品','일본어')]
screen=Image.new('RGB',(510,240),'#904822')
assert fp.bounds(other[1][0],other,1,screen,'お知らせ')[3]>=102
assert fp.bounds(other[0][0],other,0,screen,'40円値引き')[0]>=211
print('adjacent price and label check passed')

# A different two-tier heading has a centred, smaller Latin line underneath.
letterbox=(37,75,161,95)
stack=[dict(stages=['detector'],box=(43,80,156,88),source=''),
       dict(stages=['detector'],box=(19,42,184,74),source=''),
       dict(stages=['crop'],box=letterbox,source='Winter Walk'),
       dict(stages=['check5'],box=(4,30,203,103),source='ゆきの旅'),
       dict(stages=['vision'],box=None,source='ゆきの旅人')]
mark=ft.small_fields(screen,[],stack)
assert len(mark)==1 and mark[0][1]=='ゆきの旅人' and mark[0][0].subline[1]<=80
assert not ft.small_fields(screen,[],stack[:-1])
assert not ft.small_fields(screen,[],stack[1:])
print('independent stacked logo check passed')

# At four pixels of height, two detectors offset by one row share 75%.
assert ft.log.relation((0,15,25,19),(0,14,25,18))==.75
