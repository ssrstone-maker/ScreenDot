"""Offline regression checks for physical rows, protected marks and small type."""
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw,ImageChops
import api_typeset as ts
import api_composite
import ink_stock
import print_proof
import lens

def credits():
    pic=Image.new('RGB',(600,440),'#fffefa')
    pen=ImageDraw.Draw(pic)
    boxes=[(26,y,355,y+13) for y in (45,65,85)]
    for x,y,r,b in boxes:
        for p in range(x+2,r-12,13):
            pen.rectangle((p,y+1,p+3,b-2),fill='#b61c14')
            pen.line((p+3,y+4,p+10,y+4),fill='#b61c14',width=2)
    texts=['監督撮影照明編集制作音響音楽宣伝配給'+str(i) for i in range(3)]
    rows=[(boxes[i],texts[i],'일본어') for i in (0,2)]
    items=list(zip(boxes,texts,[.97]*3))
    with patch.object(print_proof.pm,'crop_read',return_value='') as reread:
        actual=print_proof.fine_print(pic,rows,items,lambda s:None)
        assert reread.call_count==2
    assert len(actual)==3 and actual[-1][0]==boxes[1]
    assert print_proof.fine_print(pic,actual,items,lambda s:None)==actual
    assert print_proof.fine_print(Image.new('RGB',pic.size,'white'),rows,items,lambda s:None)==rows
    regions=[dict(ts.local_region(i,b,s,'촬영과 편집 담당',''),ink='#B61C14',auto_margin=True)
             for i,(b,s,_) in enumerate(actual)]
    assert ts.print_scale(pic,regions)==2
    assert ts.print_scale(pic,regions[:1])==1
    guard=(421,45,446,70)
    pen.rectangle(guard,fill='#33ab80')
    source=pic.copy()
    normal=ts.fit_layer
    def retry(style,w,h):
        if w>450:raise ValueError('simulate failed double size')
        return normal(style,w,h)
    with patch.object(ts,'fit_layer',side_effect=retry):
        out,fail=ts.compose(pic,regions,[guard],scale=2)
    assert not fail and out.size==(1200,880)
    assert not ImageChops.difference(source,pic).getbbox()
    assert out.getpixel((864,110))==(51,171,128)
    for x,y,r,b in boxes:
        assert np.min(np.asarray(out.crop((2*x,2*y,2*r,2*b))))<120
    assert api_composite.reading_warning(dict(regions[0],ko='사진 […]'),2)
    assert not api_composite.reading_warning(regions[0],2)

def rotated():
    label=Image.new('RGB',(300,160),'#239d70')
    draw=ImageDraw.Draw(label)
    draw.rectangle((66,52,233,107),fill='#181614')
    for j in range(80,227,24):draw.rectangle((j,66,j+11,95),fill='white')
    label=label.rotate(24,fillcolor='#239d70')
    mask,_,angle,*rest=ink_stock.slanted(label)
    assert abs(angle+24)<=2 and not mask[0,0]
    pen=Image.new('RGB',(240,280),'white')
    d=ImageDraw.Draw(pen)
    d.rectangle((40,12,214,250),fill='red')
    d.rectangle((0,14,16,32),fill='red')
    mark=ink_stock.numeral_mask(pen,(255,0,0),[(0,0,23,45)])
    assert mark and not mark.getpixel((8,20)) and mark.getpixel((80,140))

def narrow_credits():
    lines='제작 담당자\n연출 담당자\n촬영 담당자'
    pic=Image.new('RGB',(150,130),'white')
    pen=ImageDraw.Draw(pic)
    for y in (12,24,36):
        pen.rectangle((13,y,27,y+6),fill='#252525')
    pen.rectangle((56,12,59,46),fill='#005577')
    box=(10,10,36,46)
    a=dict(ts.local_region(1,box,'制作\n演出\n撮影',lines,''),auto_margin=True,ink='#252525',align='left')
    assert ink_stock.credit_width(pic,box,a,(37,37,37),[])[2]==56
    assert ink_stock.credit_width(pic,box,a,(37,37,37),[(42,14,70,26)])[2]==42
    for x in (8,22,36):
        for y in range(8,112,13):pen.rectangle((x,y,x+6,y+7),fill='#252525')
    verse=ts.inspect_layout(pic.crop((0,48,49,128)),a)
    assert verse['print_columns']==3
    layer=ts.fit_layer(verse,98,160)
    assert all(layer.crop((j*32,0,j*32+32,160)).getbbox() for j in range(3))

def joint_mask():
    pic=Image.new('RGB',(390,360),'white')
    pen=ImageDraw.Draw(pic)
    pen.rectangle((0,150,271,241),fill='#99bccf')
    boxes=[(32,50,213,137),(212,50,294,306)]
    ink='#df2424'
    for x,y in [(34,55),(130,55),(228,55),(208,155),(228,247)]:
        pen.rectangle((x,y,x+58,y+46),fill=ink)
    pen.rectangle((298,201,306,210),fill=ink)
    regions=[dict(ts.local_region(i,q,'文字','안내',''),role='title',ink=ink,
                  auto_margin=True,vertical=bool(i)) for i,q in enumerate(boxes)]
    pair,rect,panel,mask=next(ink_stock.joined_titles(pic,regions,[]))
    assert pair==(0,1)
    assert not list(ink_stock.joined_titles(pic,regions,[boxes[0]]))
    out,issues=ts.compose(pic,regions,[])
    assert not issues and out.getpixel((301,207))==pic.getpixel((301,207))
    assert out.getpixel((209,162))==pic.getpixel((199,162))
    for q in boxes:
        assert ImageChops.difference(pic.crop(q),out.crop(q)).getbbox()

def display_runs():
    pic=Image.new('RGB',(600,820),(202,42,50))
    pen=ImageDraw.Draw(pic)
    for y in (110,230,350):
        pen.rectangle((120,y,196,y+70),fill='#ffeeaa')
    q=(100,90,220,444)
    rows=[((320,140,420,168),'春祭り','일본어')]
    found=[(q,'展示会')]
    result=print_proof.large_type(pic,rows,found)
    assert len(result)==2 and result[1][1]=='展示会'
    assert print_proof.large_type(pic,result,found)==result
    assert print_proof.large_type(Image.new('RGB',pic.size,'white'),rows,found)==rows
    core=np.zeros((300,300),bool)
    for a,b in [(5,5),(105,5),(205,5),(205,105),(205,205)]:
        core[b:b+90,a:a+90]=True
    parts=print_proof.elbow((10,20,310,320),'花火フェア',core)
    assert [s for _,s in parts]==['花火','フェア']
    assert not print_proof.pm.overlap(parts[0][0],parts[1][0])
    core[:]=True
    assert not print_proof.elbow((10,20,310,320),'花火フェア',core)

if __name__=='__main__':
    app=lens.app()
    credits()
    rotated()
    narrow_credits()
    joint_mask()
    display_runs()
    print('PASS physical rows, no duplication, fallback, 2x lettering, warnings, rotation and protected marks')
