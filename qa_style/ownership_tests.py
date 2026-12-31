"""Synthetic segmentation, failure accounting and nuisance marks. No model/network calls."""
from pathlib import Path
import os,sys
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
from unittest.mock import patch
import numpy as np
import outlined_runs as o,balloon_flow as b,page_flow,form_paint

for count in (2,3,5):
    im=Image.new('RGB',(24*count+12,32),'white')
    draw=ImageDraw.Draw(im)
    for i in range(count):
        x=10+24*i
        draw.line((x,8,x+14,22),'gray',4)
        draw.line((x,22,x+14,8),'gray',4)
    assert o.crosses(np.asarray(im),'メ'*count)
    assert not o.crosses(np.asarray(im),'日本語')
    draw.rectangle((9,6,26,24),fill='black')
    assert not o.crosses(np.asarray(im),'メ'*count)

# Removing a duplicate requires local evidence of a blank. Identical signs
# in different positions are separate units and must both remain.
im=Image.new('RGB',(330,120),'white')
labels=[[(10,y,240,y+32),'東口改札','일본어'] for y in (4,37)]
draw=ImageDraw.Draw(im)
for i,row in enumerate(labels):
    draw.text((24,row[0][1]+6),'EAST GATE ENTRANCE',fill='black',font_size=18)
    assert len(o.remove_blank_echoes(im,labels))==i+1

for offset in [0,19,52]:
    im=Image.new('RGB',(520,240),(149,149,149))
    draw=ImageDraw.Draw(im)
    rows=[]
    for x in [offset+20,offset+243]:
        draw.rounded_rectangle((x,36,x+160,198),radius=26,outline='black',width=3,fill='white')
        for left in (x+27,x+61,x+95):
            for top in (56,88,120,152):
                draw.rectangle((left,top,left+23,top+23),outline='black',width=3)
        rows.extend([[(x+24,55,x+55,178),'戻ります','일본어'],
                     [(x+58,55,x+122,178),'明日の朝に','일본어'],
                     [(x+24,55,x+122,80),'文字列','일본어']])
    with patch('vision.vertical',return_value='明日の朝に戻ります'):
        new=b.reclaim(im,rows,None)
    assert len(new)==2 and all(r[1]=='明日の朝に戻ります' for r in new)
    with patch('vision.vertical',side_effect=['東京の天気','読めません']*2):
        assert b.reclaim(im,rows,None)==rows
    result=im.copy()
    patches=b.paint(im,new,['내일 아침에 돌아올게요']*2,None)
    assert len(patches)==2
    form_paint.apply(result,patches,[])
    for q,s,l in new:
        rgb=np.asarray(result.crop(q))
        assert (rgb.min(2)<120).sum()>45
        assert np.array_equal(np.asarray(im.crop(q))[q.balloon<1],rgb[q.balloon<1])
# Overlapping vertical and horizontal readings require review, even if the
# renderer altered pixels for both. Excluded items cannot cause a false alarm.
flags=[]
rows=[(b.Speech((10,5,44,95),None,None,16),'縦書き','일본어'),((7,6,78,32),'横書き','일본어')]
page_flow.flag_crossings(rows,['세로','가로'],[0,1],[],flags)
assert flags==[0,1]
flags=[]
page_flow.flag_crossings(rows,['세로','가로'],[1],[],flags)
assert not flags
print('PASS repeated signs, symbol recognition, separate balloons, inconclusive OCR, boundary safety and review states')

