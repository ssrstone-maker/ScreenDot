"""Offline checks for placement, legibility and the PC defaults."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
import api_typeset as ts
import lens
import reading_plate as rp
import source_map
import stroke_restore
from row_delivery import Pending
from qa_style.logos import Settings

qt=lens.app()


def check_rows():
    for bg,fg in [('#f7f2ed','#101010'),('#152035','#ffffff')]:
        pic=Image.new('RGB',(360,150),bg)
        draw=ImageDraw.Draw(pic)
        draw.rectangle((204,4,216,60),fill='#d31a4b')
        box=(10,10,222,52)
        rows=[(box,'お知らせ','일본어'),((10,49,193,100),'明日','일본어')]
        assert rp.palette(pic.crop(box))[1]==fg
        im=pic.copy()
        fb=[0,1]
        assert rp.apply(pic,im,rows,['공지 사항','내일'],[0],fb,0,None,True)=={0}
        assert fb==[1]
        delta=(np.asarray(im)!=np.asarray(pic)).any(2)
        assert delta[10:49,10:204].sum()>50
        assert not delta[49:].any() and not delta[:,204:].any()
        assert not rp.apply(pic,im,rows,[Pending(['미확인']),None],[0],[],0,None,True)
        assert not rp.apply(pic,im,rows,['공지 사항','내일'],[0],[],0,None,False)
        conflict=[rows[0],((38,17,170,48),'他','일본어')]
        assert rp.safe_box(0,conflict,pic.size) is None
        assert rp.panel(pic,(10,10,23,23),'여기에 들어갈 수 없는 긴 문장',None) is None
        class Mark(tuple):
            caption=True
        marks=[(Mark(box),'題名','일본어')]
        assert not rp.apply(pic,im,marks,['제목'],[0],[0],1,None,True)


def check_contrast():
    layer=Image.new('RGBA',(40,30))
    ImageDraw.Draw(layer).rectangle((10,7,20,21),fill='white')
    for bg in ('black','white'):
        canvas=Image.new('RGB',layer.size,bg)
        old=canvas.copy()
        protected=np.zeros((30,40),bool)
        protected[:,9]=True
        rp.edge_contrast(canvas,layer,0,0,protected)
        delta=(np.asarray(canvas)!=np.asarray(old)).any(2)
        assert not delta[:,9].any() and not delta[7:22,10:21].any()
        assert bool(delta[15,21])==(bg=='white')
    label=ts.local_region(1,(7,7,81,17),'横書き','가로쓰기','')
    assert ts.print_scale(canvas,[label])==2
    assert ts.print_scale(canvas,[dict(label,keep_logo=True)])==1
    assert ts.print_scale(Image.new('RGB',(2500,300)),[label])==1
    high=ts.request_plan(canvas,'일본어',None,'gpt-6.3-astra','high')[0]
    assert 'correct source position' in high['instructions'] and high['store'] is False


def check_ends():
    for vertical in (False,True):
        def box(x,y,r,b):
            return (y,x,b,r) if vertical else (x,y,r,b)
        pic=Image.new('RGB',(200,200),'white')
        ImageDraw.Draw(pic).rectangle(box(142,16,148,40),fill='black')
        end=box(135,13,157,45)
        full=box(5,10,161,50)
        short=box(5,10,134,50)
        main=dict(box=full,source='大切な話',vertical=vertical,ink='#000000',refs=[1,2])
        line=dict(id=1,box=full,text=main['source'])
        hint=dict(id=2,box=end,text='話',votes=2)
        def check(row,hint,others=()):
            found={0:short}
            source_map.include_ends(pic,[row,*others],found,[line,hint])
            return found[0]
        assert check(main,hint)==full
        assert check(main,dict(hint,votes=1))==short
        assert check(main,dict(hint,text='他'))==short
        assert check(main,dict(hint,box=box(150,13,158,45)))==short
        assert check(main,hint,[dict(box=end)])==short
        assert check(dict(main,guards=[end]),hint)==short
        assert check(dict(main,refs=[2]),hint)==short


def check_rules():
    # Near-threshold green stripes must never be restored across new lettering.
    pic=Image.new('RGB',(180,100),(20,141,85))
    draw=ImageDraw.Draw(pic)
    for y in range(10,90,6):
        draw.line((0,y,179,y),fill=(20,137,85))
    row=dict(reidentified=True,role='text',box=(28,26,152,74))
    assert not list(stroke_restore.rules(pic,pic,[row]))
    draw.line((0,52,179,52),fill='black',width=2)
    [(rect,mask)]=list(stroke_restore.rules(pic,pic,[row]))
    assert mask.getpixel((72-rect[0],52-rect[1]))==255
    assert mask.getpixel((72-rect[0],40-rect[1]))==0


def check_label():
    pic=Image.new('RGB',(320,100),'#3874cc')
    draw=ImageDraw.Draw(pic)
    for x in range(64,232,24):
        draw.rectangle((x,35,x+18,70),'white','black',5)
    a=dict(box=(65,34,230,66),surface='plain',ink='#ffffff',outline='#000000',auto_margin=True)
    q,tile=ts.enclosed_label(pic,a,[])
    assert q[3]>70 and np.array_equal(np.asarray(tile),np.asarray(Image.new('RGB',tile.size,'#3874cc')))
    assert ts.enclosed_label(pic,a,[(65,66,72,74)]) is None
    assert ts.enclosed_label(pic,dict(a,surface='art'),[]) is None
    draw.line((40,55,290,55),fill='black',width=3)
    assert ts.enclosed_label(pic,a,[]) is None


def check_settings():
    settings=Settings()
    with patch.object(lens,'QSettings',return_value=settings), \
         patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False), \
         patch.object(lens.pc_specs,'cuda_problem',return_value=''):
        window=lens.Lens()
        try:
            for provider,style in [(2,0),(0,1),(2,0)]:
                window.provider.setCurrentIndex(provider)
                assert window.styleBox.currentIndex()==style==window.beforeWhole
                assert 'style' not in settings
            window.styleBox.setCurrentIndex(3)
            window.provider.setCurrentIndex(0)
            assert settings['style']==3==window.styleBox.currentIndex()
        finally:
            window.close()


if __name__=='__main__':
    check_rows()
    check_contrast()
    check_ends()
    check_rules()
    check_label()
    check_settings()
    print('PASS: PC placement, protected pixels, contrast, scale, prompt, mode switching')
