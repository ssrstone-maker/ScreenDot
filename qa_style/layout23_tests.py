"""Offline tests of layout verification and painted-pixel safeguards."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import layout_audit as audit
import legibility,line_groups,local_engine,context_ko,ink_lines,vision
from types import SimpleNamespace

def progress(*_):pass
def main():
    good='2月1日(0土)5日(水)'
    assert audit.date_span(good)=='2月1日(土)～5日(水)'
    for t in ('2月1日(0土)5日(月)','2月0日(火)20日(日)','20月1日(0土)5日(水)','10月2日(月)','2027年3月','1日(0円)'):
        assert audit.date_span(t)==t
    ja='일본어'
    a=[(10,0,130,22),'新商品発売情報',ja]
    b=[(70,0,190,22),'発売情報の案内',ja]
    assert audit.combine([a,b])[0][1]=='新商品発売情報の案内'
    assert audit.combine([a,[b[0],'発売情報A',ja]])[0]==a
    unrelated=[(86,0,212,26),'詳しくはこちら',ja]
    assert audit.combine([a,unrelated])==[a,unrelated]
    assert audit.combine([[(0,0,300,20),good,'중국어']])[0][1]==good
    assert audit.combine([[(0,0,300,20),good,ja]])[0][1]=='2月1日(土)～5日(水)'
    assert audit.combine([[(20,10,44,180),'おはようございます',ja],
                          [(44,12,66,172),'おはよう',ja]])==[[(20,10,66,180),'おはようございます',ja]]
    print('PASS calendar consistency, independent rows and locked identifiers')
    pic=Image.new('RGB',(320,170),'white')
    draw=ImageDraw.Draw(pic)
    face=ImageFont.truetype('C:/Windows/Fonts/YuGothM.ttc',15)
    for y in (29,51):
        draw.text((26,y),'作品のお知らせ',anchor='lt',font=face,fill='black')
    initial=[[(220,130,310,150),'発表予定',ja]]
    raw=[(27,30,128,37),(27,53,128,60)]
    for alt,expected in [(['作品のお知らせ','明日の予定'],2),(['作品のお知らせ','作品のお知らせ'],3),
                        (['予定を確認','明日の予定'],1)]:
        with patch.object(vision,'_detections',return_value=raw),patch.object(local_engine,'pen_available',return_value=True),patch.object(ink_lines,'_visual',side_effect=[['作品のお知らせ']*2,alt]):
            got=line_groups.recover(pic,initial,progress)
            assert len(got)==expected,got
    with patch.object(vision,'_detections',return_value=raw),patch.object(local_engine,'pen_available',return_value=True),patch.object(ink_lines,'_visual',side_effect=RuntimeError('unavailable')):
        assert line_groups.recover(pic,initial,progress)==initial
    print('PASS corroboration, mismatched readings, failed crop')
    start=[[(26,41,125,61),'ご案内',ja]]
    for second,expected in [(['本日の','ご案内'],'本日のご案内'),(['先日の','ご案内'],'ご案内')]:
        with patch.object(vision,'_detections',return_value=raw),patch.object(local_engine,'pen_available',return_value=True),patch.object(ink_lines,'_visual',side_effect=[['本日のご案内'],second]):
            got=line_groups.recover(pic,start,progress)
            assert got[0][1]==expected,got
    print('PASS differing line breaks and conflicting text')
    for s,v in [('折原屋','오리하라야'),('折原屋で','오리하라야에서')]:
        assert context_ko._company_label(s,'오리하야'+('에서' if s.endswith('で') else ''),{'折原屋':'oriharaya'}, {})==v
        assert context_ko._company_label(s,'다른표기',{'折原屋':'oriharaya'}, {'折原屋':'다른표기'})=='다른표기'
    print('PASS shared pronunciation and glossary priority')
    def resize_check(scale):
        p=Image.new('RGB',(340,220),'white')
        q=(7,8,325,52)
        ImageDraw.Draw(p).text((9,10),'時間を確認してください',font=ImageFont.truetype('C:/Windows/Fonts/YuGothM.ttc',28),anchor='lt',fill='black')
        image=p.resize((340*scale,220*scale))
        row=[q,'時間を確認してください',ja]
        for test,skip in ((row,{0}),([q,'商品ABC',ja],set()),([q,'新規','중국어'],set())):
            before=image.tobytes()
            legibility.repair(np.asarray(p),image,[test],['시간을 확인하세요'],scale,None,[],skip)
            assert before==image.tobytes()
        protected=[[q,'時間を確認してください',ja],[(40,9,299,52),'ABC','영어']]
        before=image.tobytes()
        legibility.repair(np.asarray(p),image,protected,['시간을 확인하세요',None],scale,None,[],set())
        assert before==image.tobytes()
        failed=[0]
        legibility.repair(np.asarray(p),image,[row],['시간을 확인하세요'],scale,None,failed,set())
        assert not failed and before!=image.tobytes()
        assert np.array_equal(np.array(image)[:7*scale],np.asarray(p.resize(image.size))[:7*scale])
    for z in (1,2):resize_check(z)
    print('PASS pixel change, untouched neighbours, no overwrite in skipped / foreign areas at 1x and 2x')
    # A truncated OCR answer can only contribute *complete* records.
    worker=SimpleNamespace(alias='QA',request=lambda *_:(200,dict(choices=[dict(finish_reason='length',message=dict(content='OK\nPARTIAL'))])))
    with patch.object(local_engine,'available',return_value=True),patch.object(local_engine,'_acquire',return_value=worker),patch.object(local_engine,'_arm'),patch.object(local_engine,'shutdown'),patch('read_votes.record'):
        for visual,lines in ((False,False),(False,True),(True,False),(True,True)):
            try:result=local_engine.chat('','',progress,visual,complete_lines=lines)
            except RuntimeError:assert not (visual and lines)
            else:assert visual and lines and result=='OK'
    print('PASS partial OCR handling; partial translation remains rejected')
if __name__=='__main__':main()
