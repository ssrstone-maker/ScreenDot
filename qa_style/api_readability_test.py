"""Offline regression tests for font, coverage, outlines and speech ownership."""
import json,os,sys
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import lens,lettering,api_typeset as ts,api_meter as meter,paper_layout,local_finish
from PIL import Image,ImageDraw,ImageChops
qt=lens.app()

def region(i,q,src,text,ink='#151515'):
    return dict(ts.local_region(i,q,src,text,''),ink=ink)

def check():
    white=region(1,(5,4,260,64),'原稿','문구를 확인해 주세요','#FFF8F5')
    column=region(2,(0,0,10,79),'撮影監督','촬영 감독 야마다 다로')
    narrow=ts.fit_layer(column,10,79)
    assert narrow.height>=70 and 7<=narrow.width<=10
    assert not column['vertical']  # do not mutate the editable response
    assert ts.fit_layer(dict(column,vertical=True),10,79).tobytes()==narrow.tobytes()
    long=dict(column,vertical=True,ko='이번 주말에는 가족과 함께 즐거운 추억을 만들어 보세요')
    strips=np.asarray(ts.fit_layer(long,34,150))[:,:,3]
    assert strips.shape==(150,34) and strips[:60,:16].any() and strips[:60,18:].any()
    for n in (10,14,22,38):
        assert ts.reading_weight(white,n)>=600
        assert lettering.choose(lettering.SANS,ts.reading_weight(white,n),white['ko'])[1]
    for height in (14,20,32,60):
        layer=ts.fit_layer(white,255,height)
        assert layer.width<=255 and layer.height<=height
        alpha=np.asarray(layer)[:,:,3]
        assert np.mean(alpha>155)>.15
    label=region(0,(3,2,15,24),'注記','주석')
    assert not ts.covered((0,0,220,35),[label])
    assert ts.covered((0,0,220,35),[dict(label,box=(0,1,92,35)),dict(label,box=(94,0,215,35))])
    assert not ts.covered((0,0,220,35),[label]*30)
    assert not ts.covered((3,26,15,48),[label],'注記')
    assert not ts.covered((0,0,18,32),[dict(label,source='桜の木の花')],'桜の木の華')
    pic=Image.new('RGB',(610,450),'#114766')
    draw=ImageDraw.Draw(pic)
    blocks=[]
    for i in range(3):
        x=20+188*i
        draw.ellipse((x,10,x+154,282),fill='white',outline='black',width=3)
        for pos in (x+49,x+85):
            for y in range(64,223,24):
                draw.rectangle((pos,y,pos+10,y+13),fill='black')
        blocks.append(dict(region(i,(x+47,62,x+99,226),'話','안녕하세요'),role='dialogue'))
    assert local_finish.dialogue_page(pic)
    patches=paper_layout.plan(pic,blocks,[],ts.fit_layer)
    assert len(patches)==3
    protect=[blocks[-1]['box']]
    out,issues=ts.compose(pic,blocks[:2],protect)
    assert not issues
    assert ImageChops.difference(pic.crop(protect[0]),out.crop(protect[0])).getbbox() is None
    assert ImageChops.difference(pic.crop(blocks[0]['box']),out.crop(blocks[0]['box'])).getbbox()
    assert out.getpixel((20,146))==pic.getpixel((20,146))
    with TemporaryDirectory() as td,patch.object(meter,'DB',Path(td)/'meter.db'),patch.object(meter.http.client,'HTTPSConnection') as client:
        resp=client.return_value.getresponse.return_value
        resp.status=200
        resp.read.return_value=json.dumps(dict(status='incomplete',incomplete_details={'reason':'max_output_tokens'},
            usage=dict(input_tokens=100,output_tokens=16000,output_tokens_details={'reasoning_tokens':16000}))).encode()
        try:
            meter.post('sk-'+'mock',dict(model='gpt-6.3-astra'),meter.counts(100,0,2000),
                       lambda data:ts.parse(data,{}),whole=True,vision=('10x10','original'))
        except ValueError as exc:assert '출력 한도' in str(exc)
        else:raise AssertionError('incomplete response accepted')
        assert client.return_value.request.call_count==1
        log=meter.records()[0]
        assert log['reasoning_tokens']==16000 and log['status']=='출력 한도 도달' and log['cost']>0
    print('PASS weights / edge coverage / independently anchored speech / costed incomplete response')

if __name__=='__main__':check()
