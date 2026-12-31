"""Offline: prior boxes must have zero influence on redetection or the saved pixels."""
import os,sys
from pathlib import Path
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw,ImageChops
import lens,api_typeset as ts,api_meter,source_map,letter_pass

app=lens.app()
pic=Image.new('RGB',(340,190),'#efb3a2')
pen=ImageDraw.Draw(pic)
pen.rectangle((21,19,120,171),outline='#191919',width=3,fill='white')
pen.rectangle((168,9,323,98),outline='black',width=2,fill='white')
for y in [46,85,124]:pen.rectangle((60,y,82,y+16),fill='#171717')
pen.text((184,28),'Caption',font=ts.face(27,True),fill='#171717')
before=pic.tobytes()
lines=[((56,44,86,145),['文字列']),((179,27,302,67),['Caption'])]
def rerun(box):
    regions=[dict(ts.local_region(i,box,s,k,''),auto_margin=True,role='dialogue',
                  ink='#171717',left=2,top=0,right=6,bottom=10)
             for i,(s,k) in enumerate([('文字列','새 대사'),('Caption','제목')])]
    return source_map.relocate(pic,regions,lines=lines)
rows=rerun((1,1,5,5))
assert rows==rerun((150,101,315,160)) and rows==rerun(None)
assert [a['box'] for a in rows]==[q for q,_ in lines]
assert not any('left' in a for a in rows)
with patch.object(api_meter,'post',side_effect=AssertionError('offline')):
    for scale in (1,2):
        backgrounds=[]
        out,issues=ts.compose(pic,rows,[],scale=scale,on_background=backgrounds.append)
        assert len(backgrounds)==1 and not issues,issues
        clean=backgrounds[0]
        assert pic.tobytes()==before and clean.size==out.size
        for rect in [(50,37,94,150),(174,20,307,80)]:
            q=tuple(z*scale for z in rect)
            assert clean.crop(q).getextrema()[0][0]>239
            assert out.crop(q).getextrema()[0][0]<100
        if scale==1:
            for q in [(21,19,25,171),(117,19,121,171),(165,102,315,158)]:
                assert out.crop(q).tobytes()==clean.crop(q).tobytes()==pic.crop(q).tobytes()
    unknown=source_map.relocate(pic,rows,lines=[])
    out,issues=ts.compose(pic,unknown,[])
    assert len(issues)==2 and out.tobytes()==before
    assert not any(a['box']!=(0,0,0,0) for a in unknown)
    stage=letter_pass.LetterPass(ts.fit_layer)
    try:stage.draw(pic.copy())
    except RuntimeError:pass
    else:raise AssertionError('letters drawn before clean background')
    board=Image.new('RGB',(320,120),'white')
    pen=ImageDraw.Draw(board)
    pen.line((0,70,319,70),fill='black',width=2)
    pen.text((52,36),'Title',font=ts.face(24,True),fill='black')
    guard=(0,70,320,72)
    backgrounds=[]
    out,errors=ts.compose(board,[dict(rows[1],role='text',box=(48,34,155,77))],[],on_background=backgrounds.append)
    assert not errors and out.crop(guard).tobytes()==board.crop(guard).tobytes()==backgrounds[0].crop(guard).tobytes()
print('PASS independent coordinates, no stale fallback, source immutability, border preservation, background-before-type, 1x/2x')
