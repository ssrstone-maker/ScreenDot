"""Regression tests for on-device corroboration without model or network access."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from unittest.mock import patch
import api_typeset as ts
import source_map,short_ja,print_crosscheck as pc
from poster_map import PrintBox

def check_labels():
    im=Image.new('RGB',(480,190),'white')
    rows=[[(4,4,79,52),'E','일본어'],[(178,10,240,46),'任務Ｄ','일본어']]
    cores=[(21,20,58,36)]
    assert pc.compact_labels(im,rows,cores,lambda *_:('任務C',.98))==rows
    assert pc.compact_labels(im,rows,cores,lambda *_:('任務E',.65))==rows
    assert pc.compact_labels(im,rows,cores,lambda *_:('作戦E',.96))==rows
    revised=pc.compact_labels(im,rows,cores,lambda *_:('任務E',.96))
    assert [v[1] for v in revised]==['任務Ｄ','任務E']
    assert short_ja.short('任務 ZXAAQZ','',{})=='임무 ZXAAQZ'
    assert short_ja.short('スペシャルミッション','',{})=='스페셜 미션'
    assert short_ja.short('作戦Ｃ','',{})=='작전 C'

def check_caption():
    page=Image.new('RGB',(480,350),'white')
    rows=[[PrintBox((20,40,62,56)),'東京社','일본어']]
    lines=[((20,49,201,83),'東京社一郎',.81)]
    with patch('local_engine.read_line',return_value='東京社 山田 一郎'):
        out=pc.captions(page,rows,lines,lambda _:None)
        assert out[0][1]=='東京社 山田 一郎' and out[0][0][1]>49
        guarded=rows+[[(99,50,200,93),'別冊','일본어']]
        assert pc.captions(page,guarded,lines,lambda _:None)==guarded

def check_logo():
    page=Image.new('RGB',(360,150),'white')
    page.paste('#206080',(247,40,272,84))
    q=(4,25,245,95)
    row=dict(box=(67,26,280,90),source='夏休みの',role='logo',refs=[7],ink='#206080',outline='#FFFFFF')
    hint=dict(id=7,box=(189,24,285,99),text='みの',votes=2)
    for v,extra,expected in [(hint,[],row['box']),(dict(hint,votes=1),[],q),
                              (hint,[dict(box=(249,26,270,90))],q)]:
        found={0:q}
        source_map.include_ends(page,[row]+extra,found,[v])
        assert found[0]==expected
    label=dict(role='caption',source='お知らせ',ko='전체 안내문',box=(10,20,65,28))
    assert ts.print_scale(page,[label]*10)==4
    assert ts.print_scale(Image.new('RGB',(1260,860)),[label]*10)<4

if __name__=='__main__':
    check_labels()
    check_caption()
    check_logo()
    print('Print cross-check OK')
