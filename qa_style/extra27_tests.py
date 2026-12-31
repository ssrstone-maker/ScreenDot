"""General layout and safety invariants using generated images."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from unittest.mock import patch
from PIL import Image,ImageDraw,ImageChops
import second_reading as sr,line_cleanup
for x,y in [(14,0),(130,130),(62,30)]:
    q=(x,y,x+114,y+60)
    item=dict(box=q,source='あれっ',target='어라',lang='일본어',kind='Speech')
    obs=[dict(box=q,source='高山',stages=['ground','reread'])]
    propose=lambda rows,terms={}:list(sr.propose((380,330),rows,obs,terms))
    assert propose([item])==[(0,q,'高山')]
    for flag in ('footer','protected','pending'):
        assert not propose([dict(item,**{flag:True})])
    assert not propose([item],{'高山':'지정'})
    assert not propose([dict(item,source='高山')])
    assert not propose([item,dict(item,lang='영어')])
    assert not propose([dict(item,source='C20')])
    assert not list(sr.propose((380,330),[item],[dict(obs[0],stages=['tile/1'])],{}))
    for w in (15,23):
        pic=Image.new('RGB',(420,600),'white')
        z=(x,y,x+w,y+16*w)
        draw=ImageDraw.Draw(pic)
        for j in range(16):
            draw.rectangle((x+3,y+j*w+3,x+w-5,y+j*w+w-4),fill='black')
        row=dict(item,box=z,source='北海道新聞出版部',target='홋카이도 신문 출판부')
        events=[]
        run=lambda items:sr.column(pic,pic,items,None,lambda **d:events.append(d))
        assert run([dict(row,protected=True)]) is pic
        assert run([row,row]) is pic
        out=run([row])
        assert len(events)==1 and out is not pic
        check=out.copy()
        check.paste(pic.crop(z),z)
        assert ImageChops.difference(pic,check).getbbox() is None
        assert ImageChops.difference(pic,out).getbbox()
with patch('name_restore.improve',return_value='새 이름'):
    pic=Image.new('RGB',(540,280),'white')
    render=pic.copy()
    ImageDraw.Draw(render).rectangle((166,82,246,103),fill='red')
    ImageDraw.Draw(render).rectangle((252,87,258,102),fill='blue')
    rows=[dict(item,box=(192,45,222,163)),dict(item,box=(251,74,266,111),protected=True)]
    out=line_cleanup.finalize(pic,render,rows,[],None,{},lambda **d:None)
    assert rows[0]['target']=='새 이름' and rows[1]['target']=='어라'
    assert out.getpixel((166,82))!=(255,0,0)
    assert out.getpixel((255,90))==(0,0,255)
print('PASS evidence, protected rows, column bounds, reflow and neighboring text')

import evidence_final as ef
for x,y in [(12,30),(180,85)]:
    w,h=170,32
    q=(x,y,x+w,y+h)
    b=(x,y+2*h,x+w,y+3*h)
    pic=Image.new('RGB',(490,310),'white')
    draw=ImageDraw.Draw(pic)
    draw.rectangle((x+30,y+2*h+4,x+w-20,y+3*h-8),fill='black')
    v=dict(source='駅前で会いましょう',target='역 앞에서 만나요',kind='tuple',lang='일본어')
    items=[dict(v,box=q),dict(v,box=b)]
    obs=[dict(items[0],stages=['layout']),dict(items[1],stages=['recognition'])]
    assert list(ef.duplicate_rows(items,obs,{}))==[(0,1)]
    for stages in (['panel'],['check4'],['mosaic'],['recognition']):
        assert not list(ef.duplicate_rows(items,[dict(obs[0],stages=stages),obs[1]],{}))
    assert not list(ef.duplicate_rows(items,obs,{'駅前':'광장'}))
    assert not list(ef.duplicate_rows([items[0],dict(items[1],footer=True)],obs,{}))
    pic.paste(pic.crop(b),q[:2])
    old=pic.copy()
    events=[]
    ef.resolve(pic,old,items,obs,{},None,lambda s:None,lambda **ev:events.append(ev),lambda *args:('',''))
    assert not events
    clip=Image.new('RGB',(186,180),'#14427a')
    ImageDraw.Draw(clip).ellipse((10,3,180,175),fill='white')
    tile=ef.speech_tile(clip,'새벽 기차를 탔어요',None,((255,255,255),(0,0,0)))
    assert tile and tile.getpixel((1,1))==clip.getpixel((1,1))
assert ef.supports('公園に行きましょう','公園に行きましょう','공원에 갑시다',{})
assert not ef.supports('会議は13時です','会議は13時です','회의는 15시입니다',{})
assert not ef.supports('公園に行きましょう','駅の前で会いましょう','역 앞에서 만납시다',{})
print('PASS repeated captions, protected quantities, verified gaps, bubble margins')
from delivery_checks import yen
assert yen('合計五千円','합계 오천 원입니다',{})=='합계 오천 엔입니다'
assert yen('金額30円','금액 30원',{})=='금액 30엔'
assert yen('金額30円','금액 31원',{})=='금액 31원'
assert yen('100円と20ウォン','100엔과 20원',{})=='100엔과 20원'
assert yen('金額30円','금액 30원',{'金額':'금액'})=='금액 30원'
assert yen('四円形','네 원형',{})=='네 원형'
print('PASS yen prices, mixed currencies and protected user terms')
