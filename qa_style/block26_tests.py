"""Independent layout, semantic, and fail-safe cases for magazine type."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from unittest.mock import patch
import block_read as b, book_copy as copy

ja='일본어'
pic=Image.new('RGB',(700,500),'white')
for x in range(0,700,9):ImageDraw.Draw(pic).line((x,0,x,500),fill='black',width=2)
for off in (0,80,160):
    a=(20+off,22,105+off,58)
    m=(110+off,22,249+off,58)
    group=b.union(a,m)
    p=[(group,'新しい冒険の始まり')]
    rows=[[a,'新しい',ja],[m,'冒険の始まり',ja]]
    for data in [rows,rows[::-1]]:
        out=b.blocks(pic,data,[p],[])
        assert len(out)==1 and out[0][1]==p[0][1],out
        assert b.blocks(pic,out,[p],[])==out
    assert b.blocks(pic,rows,[],[])==rows
    guarded=[*rows,[(75+off,23,182+off,54),'BookClub','영어']]
    assert b.blocks(pic,guarded,[p],[])==guarded
    assert b.blocks(pic,rows,[[(group,'新しい冒険の始まり5')]],[])==rows
    assert b.blocks(pic,rows,[[(group,'関係のない本')]],[])==rows
    rows=[[a,'第',ja],[m,'位女性編',ja]]
    p=[(a,'第26位'),(m,'女性編')]
    assert b.blocks(pic,rows,[p],[])==rows
    out=b.blocks(pic,rows,[p],['第26位 女性編'])
    assert len(out)==1 and out[0][1]=='第26位女性編',out
    assert b.blocks(pic,rows,[p],['第27位 女性編'])==rows
    other=[(500,100,682,152),'新しい冒険の始まり',ja]
    assert b.compact_rows([[group,other[1],ja],other],[])==[[group,other[1],ja],other]
print('PASS adjacent lettering at three offsets, foreign text, digits, repeated locations')
assert copy.direct('第８位女性編')=='여성 부문 8위'
assert copy.direct('全１４巻無料')=='총 14권 무료'
assert copy.direct('最大120ページ')=='최대 120페이지'
assert copy.direct('8話しかない') is None
rows=[[a,'冒険者の村',ja],[m,'単行本',ja]]
with patch('local_engine.chat',return_value='{"0":"모험가 4명"}'):
    assert copy.check(rows,['여행 마을','책'],lambda _:None,{},True)==['여행 마을','단행본']
with patch('local_engine.chat',side_effect=RuntimeError()):
    assert copy.check(rows,['여행 마을','책'],lambda _:None,{},True)==['여행 마을','단행본']
with patch('local_engine.chat',return_value='{"0":"모험가의 마을"}'):
    assert copy.check(rows,['여행 마을','책'],lambda _:None,{},True)==['모험가의 마을','단행본']
    assert copy.check(rows,['여행 마을','책'],lambda _:None,{'単行本':'책'},True)==['모험가의 마을','책']
print('PASS numeric, glossary, failed or corrected reply paths')

import block_type,lens
app=lens.app()
sample=np.full((104,300,3),[247,205,110],dtype=np.uint8)
sample[20:87,30:270:2]=33
assert block_type.ink_extent(sample,(30,25,270,75))==(30,20,270,87)
for scale in [1,2]:
    canvas=Image.fromarray(sample).resize((300*scale,104*scale))
    saved=np.array(canvas)
    rect=b.Block((30,25,270,75))
    other=(255,0,300,100)
    skipped=[0]
    args=([ (rect,'広い地域で',ja),(other,'Book','영어')],['넓은 지역에서','Book'],scale,None,skipped)
    block_type.finish(sample,canvas,*args,{0})
    assert np.array_equal(saved,np.asarray(canvas)) and skipped==[0]
    block_type.finish(sample,canvas,*args,set())
    assert not skipped and not np.array_equal(saved,np.asarray(canvas))
    assert np.array_equal(saved[:,255*scale:],np.asarray(canvas)[:,255*scale:])
    assert np.array_equal(saved[:20*scale],np.asarray(canvas)[:20*scale])
print('PASS clipped ink, 1x and 2x rendering, skip and neighbor constraints')

import offer_pairs as op
def run(items,layout=(),views=(),terms=None):
    return op.refine(pic,[[q,t,ja] for q,t in items],layout,views,terms)
for n,unit,offer in [(23,'巻','無料'),(39,'冊','限定'),(4,'時間','割引')]:
    a=(44,95,160,154)
    d=(26,146,163,201)
    num=str(n)+unit
    items=[(a,num+offer),(d,offer)]
    assert [r[1] for r in run(items)]==[num,offer]
    assert run(items,terms={num+offer:'사용자 번역'})[0][1]==num+offer
    assert run([(a,num+offer),((182,146,300,201),offer)])[0][1]==num+offer
    assert run([(a,num+offer),(d,'EVENT')])[0][1]==num+offer
    assert run([(a,num+offer),(d,'重要')])[0][1]==num+offer
    assert run([(a,num+offer),(d,offer),((77,120,111,136),'ABC')])[0][1]==num+offer
layout=[((167,94,320,155),'510'),((327,98,369,151),'円')]
assert len(run([(a,'年額')],layout,['年額510円']))==2
assert len(run([(a,'年額')],layout,['年額511円']))==1
assert len(run([(a,'年額')],layout,[]))==1
assert copy.direct('毎週半額')=='매주 반값'
assert copy.direct('月額970円')=='월 970엔'
assert copy.direct('初回無料')=='첫 회 무료'
pair=[(a,'毎日300pt')]
assert run([(a,'毎日3000')],pair,['毎日300pt']*2)[0][1]=='毎日300pt'
assert run([(a,'毎日3000')],pair,['毎日300pt'])[0][1]=='毎日3000'
assert run([(a,'毎日1000')],pair,['毎日300pt']*2)[0][1]=='毎日1000'
print('PASS separate unit, corroborated numeric suffix, periodicity, adjacent benefits and negatives')

import offer_ink
for plate,signal in [([255,255,255],[41,94,180]),([210,84,39],[250,250,250])]:
    raw=np.empty((200,260,3),np.uint8)
    raw[:]=plate
    for y in (51,91,130):
        raw[y:y+20,65:130]=signal
    original=(53,42,145,137)
    found=offer_ink.reach(raw,original,False)
    assert found and found[0][3]>=150,found
    photo=Image.fromarray(raw)
    offer_ink.finish(raw,photo,[(b.Block(original),'週額',ja),((110,140,164,180),'Shop','영어')],['주','Shop'],1,None,set())
    assert np.array_equal(raw,np.asarray(photo))
assert not offer_ink.reach(np.full((80,100,3),250,dtype=np.uint8),(10,10,70,60),False)
print('PASS clipped coloured strokes, reverse type, protected neighbour and blank field')

import composite
for k in (1,2):
    for offset in (0,39):
        box1=b.Block((25+offset,20,165+offset,62))
        box2=b.Block((21+offset,62,170+offset,104))
        tile=Image.new('RGB',(270,154),'white')
        draw=ImageDraw.Draw(tile)
        draw.rectangle((12+offset,10,185+offset,115),fill=(80,145,231))
        for y in (29,70):
            for x in range(33,147,20):draw.rectangle((x+offset,y,x+offset+12,y+23),outline='black',fill='white',width=2)
        group=[(box1,'14話',ja),(box2,'限定',ja)]
        placed=[]
        output=composite.render(tile,group,['14화','한정'],1,scale=k,unplaced=placed)
        assert output.size==(270*k,154*k) and not placed
        assert np.array_equal(np.asarray(tile.resize(output.size))[:,236*k:],np.asarray(output)[:,236*k:])
        for q,s,l in group:
            assert np.asarray(output.crop(tuple(v*k for v in q))).std()>20
        snapshot=output.copy()
        offer_ink.finish(np.asarray(tile),output,group,['14화','한정'],k,None,{0,1})
        assert np.array_equal(np.asarray(snapshot),np.asarray(output))
print('PASS end-to-end typesetting of stacked offers, two positions, two scales, exclusions')
