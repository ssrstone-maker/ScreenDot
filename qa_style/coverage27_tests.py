"""Local synthetic data only. No field references imported."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from PIL import Image,ImageDraw
import coverage_rescue as cr,coverage_log as log,delivery_checks as dc, text_regions as tx
import numpy as np
from unittest.mock import patch
import json,vision,context_ko,quality

def test():
    pic=Image.new('RGB',(600,400),'white')
    for x,y in [(6,16),(211,20),(48,252)]:
        p=x,y,x+128,y+34
        side=x+144,y,x+240,y+30
        ns=x,y+65,x+128,y+101
        ledger,token=log.start(pic)
        try:
            rows=[[p,'12日','일본어'],[side,'SodaBox','영어']]
            log.rows('page',rows)
            proposals=[(3.5,p,'12日間','page'),(3.4,ns,'楽しい週末','page'),
                        (4,side,'誤答','page'),(4.2,p,'72時間','page')]
            revised=cr.combine(pic,rows,proposals)
            assert [t for _,t,_ in revised]==['12日間','SodaBox','楽しい週末']
            output=pic.copy()
            draw=ImageDraw.Draw(pic)
            draw.rectangle((p[0]+10,p[1]+10,p[0]+28,p[1]+22),fill='black')
            output=pic.copy()
            missed=[0]
            fixed=dc.check(pic,output,revised,['12일간','',''],missed,None,lambda a:None)
            assert not missed and fixed.crop(p).tobytes()!=pic.crop(p).tobytes()
            assert fixed.crop(side).tobytes()==pic.crop(side).tobytes()
            log.finish(revised,['12일간','','즐거운 주말'],[0,2],[],pic,fixed,0)
            assert [row['state'] for row in ledger['rows']]==['painted','excluded','unchanged']
            assert all(v.get('state')!='open' for v in ledger['candidates'])
            assert cr.combine(pic,[],[(3.5,p,'楽しい週末','page'),(3.5,ns,'楽しい週末','page')])[1][0]==ns
        finally:log.close(token)
    # A page-level reading often reflows a pair of printed columns into one.
    left=(60,40,99,170)
    right=(102,40,145,170)
    source=[[right,'高原の','일본어'],[left,'青い空','일본어']]
    assert len(cr.combine(pic,source,[(3.8,right,'高原の青い空','page')]))==2
    assert cr.combine(pic,source,[(3.9,(104,39,146,172),'高原の青い空','page')])[1][1]=='高原の'
    assert not dc.conserved('MiniShopで8時間','MiniSh0p에서 8시간')
    assert not dc.conserved('12日間','2일간')
    assert not dc.conserved('約束','約束')
    assert context_ko._reply('{"1":"아","1":"어"}')=={}
    with patch('local_engine.available',return_value=True),patch('local_engine.chat',return_value='{"0":"다른 말","1":"15시간","2":"누락","3":"추가"}'):
        tr=['내 용어','12시간','이전 번역','기존 문장']
        dc.proof([[p,'森の丘','일본어'],[side,'12時間','일본어'],[p,'対象外','일본어'],[ns,'BrandX','영어']],tr,[0,1,3],{'森の丘':'내 용어'},lambda msg:None)
        assert tr==['내 용어','12시간','이전 번역','기존 문장']
    batch={'0':dict(ja='日本語'),'1':dict(ja='本当')}
    assert dc.answers('{"0":["일본어"],"1":{"ja":"本当","draft_ko":"사실"}}',batch)=={'0':'일본어','1':'사실'}
    assert dc.answers('{"results":[{"id":1,"ko":"사실"},{"id":0,"source":"本当","target":"거짓"}]}',batch)=={'1':'사실'}
    assert dc.answers('{"0":"다른 말","0":"중복","1":{"id":0,"ko":"오류"}}',batch)=={}
    assert dc.answers('[{"id":1,"ko":"사실"},{"id":1,"ko":"거짓"}]',batch)=={}
    assert dc.answers('{"0":["답","여럿"],"1":{"ja":"아님","ko":"오류"}}',batch)=={}
    print('PASS candidate tracking, lost suffix, unit, 3 translations/positions, duplicate IDs, literal identifiers, fixed and excluded rows, repaint bounds')
if __name__=='__main__':test()
