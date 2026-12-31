"""Regression tests use independent content, placements and conflict cases."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unittest.mock import patch
from PIL import Image,ImageDraw
import offer_text as ot,poster_recovery as pr,context_ko as ko

tests=[
('全１３２話読み放題','총 132화 무제한 열람'),
('期間限定最大87冊無料公開中','기간 한정 최대 87권 무료 공개 중'),
('5巻分試し読み拡大','5권 분량 미리보기 확대'),
('第７位女性編','여성 부문 7위'),
('期間2028/2/29(火)18時まで','기간 2028/2/29(화) 18시까지'),
('2027年9月6日8時から','2027/9/6 8시부터'),
('配信期間9/2513:40まで','배포 기간 9/25 13:40까지'),
('アオコミックス限定','아오코믹스 한정')]
for s,want in tests:assert ot.translate(s,True)==want,(s,ot.translate(s,True))
for s in ['1/121:30','9/3131:01','2027/2/2914:44','23/3011:00','5/2511:78']:
    assert ot.spaced(s)==s,s
for s in ['12/25','2025/2/29まで','3/40まで','世界最大','最大','話','7話ではない','先行公開しない']:
    assert not ot.translate(s,False),s
print('PASS quantities, names, deadlines, ambiguous dates and negative controls')

im=Image.new('RGB',(960,480),'white')
for x in range(0,960,12):ImageDraw.Draw(im).line((x,0,x,480),fill='black',width=2)
ja='일본어'
a=(40,18,320,72)
b=(50,201,316,260)
c=(45,421,328,475)
w='最大65作品無料'
rows=[[a,'最大',ja],[b,'予約開始',ja]]
blocks=[[(a,w),(c,'予約開始')],[(a,w)]]
got=pr.reconcile(im,rows,blocks,[],None,budget=0)
assert [q for q,s,_ in got if s==w]==[a] and len(got)==2,got
assert pr.reconcile(im,got,blocks,[],None,0)==got
blocks[1].append((c,'予約開始'))
got=pr.reconcile(im,rows,blocks,[],None,0)
assert len(got)==3 and [q for q,s,_ in got if s=='予約開始']==[b,c]
for original in ('最大66作品','Summer','秋Shop'):
    rows=[[a,original,ja]]
    assert pr.reconcile(im,rows,[[(a,w)]]*2,[],None,0)==rows
assert not pr.reconcile(im,[],[[(a,w)]],[],None,0)
assert not pr.reconcile(Image.new('RGB',im.size),[],blocks,[],None,0)
assert pr.simplify([[a,w,ja],[a,w,ja],[c,w,ja]])==[[a,w,ja],[c,w,ja]]
print('PASS matching views, missing quantity, duplicate locations, retained foreign print and conflicting digits')
with patch('local_engine.available',return_value=True),patch('catalog_ko.resolve',return_value={}),\
        patch('local_engine.chat',return_value='{"1":"달빛 정원","2":"잘못된 99번"}'),\
        patch('context_ko._translate_rows',return_value=['원래 번역']) as fallback:
    values=ko.translate([[a,'全12巻無料',ja],[b,'月光の庭',ja],[c,'風の中の3人',ja]],lambda _:None,None)
    assert values==['총 12권 무료','달빛 정원','원래 번역'],values
    assert len(fallback.call_args.args[0])==1
print('PASS editorial batch and rejected numeric change')
