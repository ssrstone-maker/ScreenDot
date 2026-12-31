"""Check location evidence without depending on a particular poster or model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
from unittest.mock import patch
import poster_recovery as pr,text_regions as tx,context_ko as ko

im=Image.new('RGB',(720,640),'white')
for x in range(0,720,13):ImageDraw.Draw(im).line((x,0,x,640),fill='black',width=2)
ja='일본어'
a=tx.Speech((500,40,632,365),None,(255,255,255),44)
x=(253,48,342,176)
y=(253,176,342,287)
base=[[a,'青空と海の青春ラブ',ja]]
top='青空と海の'
bottom='青春ラブコメ'
peer=[(tuple(a),top+bottom)]
unreliable=[(x,top),(y,bottom)]
out=pr.reconcile(im,base,[peer,unreliable],[top+'\n'+bottom],None,0)
assert len(out)==1 and out[0][0]==a and out[0][0].verified_title and not hasattr(a,'verified_title') and out[0][1]==top+bottom,out
assert pr.reconcile(im,base,[unreliable],[top+'\n'+bottom],None,0)[0]==base[0]
print('PASS anchored title retained and fragments on distant artwork rejected')

first=[(490,90,555,400),'不思議な世界',ja]
last=[(415,187,475,360),'世界',ja]
assert pr.simplify([first,last])[0][1]=='不思議な'
assert pr.simplify([first,[(20,20,80,170),'世界',ja]])[0][1]==first[1]
stamp='2031年7月9日13時まで'
prior=[[(30,450,332,490),'3号年'+stamp+'号',ja]]
near=(35,455,317,489)
assert pr.reconcile(im,prior,[[(near,stamp)]],[],None,0)[0][1]==stamp
assert pr.reconcile(im,prior,[[(near,stamp.replace('13時','14時'))]],[],None,0)==prior
print('PASS adjoining columns and numeric noise require matching source')
with patch('local_engine.available',return_value=True),patch('catalog_ko.resolve',return_value={}),\
     patch('local_engine.chat',return_value='{"1":"결혼을 해요"}'),\
     patch('context_ko._translate_rows',return_value=['이혼해요']) as fallback:
    assert ko.translate([[x,'第4巻',ja],[y,'離婚します',ja]],lambda _:None,None)==['4권','이혼해요']
    assert fallback.called
print('PASS reversed meaning rejected')
