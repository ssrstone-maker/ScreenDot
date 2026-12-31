"""Guard against overwriting display lettering, panel borders and codes."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['QT_QPA_PLATFORM']='offscreen'
from PIL import Image,ImageDraw
import numpy as np
from unittest.mock import patch
import ink_repair,second_reading,display_type,form_paint,lettering,delivery_checks
# Different label positions, background hues and neighbouring text.
for color in ((24,96,185),(160,42,100),(40,138,119)):
    for x in (23,80):
        im=Image.new('RGB',(480,150),'white')
        d=ImageDraw.Draw(im)
        d.rounded_rectangle((x,54,x+131,95),radius=20,fill=color)
        for col in range(x+27,x+109,19):
            d.rectangle((col,62,col+11,85),fill='white')
        d.rectangle((x+143,68,x+221,80),fill=color)
        rows=ink_repair.labels(im,[[(x+20,50,x+230,99),'開演時間 18時','일본어']])
        assert len(rows)==2 and rows[1][1]=='18時'
        patches=ink_repair.paint(im,rows,['공연 시각','18시'],None)
        assert 0 in patches
        after=im.copy()
        form_paint.apply(after,patches,[])
        a=np.asarray(im);b=np.asarray(after)
        assert np.array_equal(a[:,:x+11],b[:,:x+11])
        assert np.array_equal(a[:,x+132:],b[:,x+132:])
        assert (b[58:90,x+15:x+116].min(2)>220).sum()>90
# A typed display must not be re-painted based on residual edges alone.
im=Image.new('RGB',(440,200),'white')
q=display_type.Display((10,60,429,114))
with patch.object(second_reading,'tasks',return_value=[]),patch.object(second_reading,'residue',side_effect=lambda p,img,rows,*args: img if rows[0]['protected'] else None):
    out=second_reading.apply(im,im,[[q,'新作発売','일본어']],['신작 발매'],[0],[],[],None,{},lambda *_:None,lambda **_:None)
    assert out is im
# A mismatching price alone cannot override the original.
rows=[[(0,0,210,36),'12,300(税込)','일본어']]
with patch('vision.read',return_value=('¥12,800(税込)',.99)):
    assert ink_repair.verify_tokens(im,rows,['¥12,300(税込)'])==rows
with patch('vision.read',return_value=('¥12,300(税込)',.99)):
    assert ink_repair.verify_tokens(im,rows,['¥12,300(税込)'])[0][1]=='¥12,300(税込)'
print('PASS coloured labels, bordering content, display protection and currency consensus')