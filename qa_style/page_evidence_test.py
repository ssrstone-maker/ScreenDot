"""Exercise the corroboration gate, language selection and export without any server."""
from pathlib import Path
import os,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['QT_QPA_PLATFORM']='offscreen'
from unittest.mock import patch
from types import SimpleNamespace
from PIL import Image,ImageDraw
import numpy as np
import lens,vision,completion,composite,context_ko,ink_lines,source_guard
import page_evidence as ev
import local_engine

qt=lens.app()
def progress(message):pass
progress.precise=True
def check():
    assert not list(ev.parse('禁止 [900,2,875,128]\n禁止 [0,0,1200,122]',(400,300)))
    parsed=list(ev.parse('予約受付中 [100,200,600,400]\n[100,600,600,800] 予約受付中',(400,300)))
    assert parsed==[((40,60,240,120),'予約受付中'),((40,180,240,240),'予約受付中')]
    pic=Image.new('RGB',(400,300),'white')
    d=ImageDraw.Draw(pic)
    for rect,_ in parsed:d.ellipse(rect,fill='#476893')
    a,b=parsed
    initial=[[a[0],a[1],'일본어']]
    with patch.object(ink_lines,'_visual',return_value=['別の文字']):
        assert ev.corroborate(pic,initial,parsed,progress)==initial
    with patch.object(ink_lines,'_visual',return_value=['予約受付中']),patch.object(vision,'read',return_value=('',0)):
        result=ev.corroborate(pic,initial,parsed,progress)
        assert len(result)==2 and isinstance(result[1][0],ev.Note)
        with patch.object(vision,'read',return_value=('予約受付中',.98)):
            assert type(ev.corroborate(pic,initial,parsed,progress)[1][0])==tuple
    for size in [1,2]:
        unplaced=[]
        out=composite.render(pic,result,['','예약 접수 중'],1,scale=size,unplaced=unplaced)
        assert unplaced==[1]
        if size==1:
            assert np.array_equal(np.asarray(pic),np.asarray(out))
            w=SimpleNamespace(unplaced={1},applied=(0,set()),displayRows=result,displayTr=['','예약 접수 중'],result=lens.pix(out))
            assert lens.Lens.exportResult(w).height()>pic.height
            w.applied=(0,{1})
            assert lens.Lens.exportResult(w).height()==pic.height
    with patch.object(local_engine,'pen_available',return_value=True),patch.object(ev,'page',side_effect=RuntimeError('bad')):
        assert ev.review(pic,initial,'일본어',progress)==initial
    with patch.object(ev,'page',side_effect=AssertionError('not a visual request')):
        assert ev.review(pic,initial,'영어',progress)==initial
        assert ev.review(pic,initial,'일본어',lambda s:None)==initial
    with patch.object(vision,'read',return_value=('MOONLIGHT',.98)):
        rows=ev.protect_symbols(pic,[[a[0],'MOロNLIGHT','일본어'],[b[0],'海の光','일본어']])
        assert source_guard.selected(rows,'일본어')==[[b[0],'海の光','일본어']]
    with patch.object(ink_lines,'_visual',return_value=['利用料210円']):
        old=[[a[0],'利用料200円','일본어']]
        assert ev.corroborate(pic,old,[(a[0],'利用料210円')],progress)==old
    assert context_ko._company_label('盛岡市','모오카 시',{'盛岡':'morioka'}, {})=='모리오카시'
    assert context_ko._company_label('盛岡市','모오카 시',{'盛岡':'morioka'}, {'盛岡':'모오카'})=='모오카 시'
    def retry(rows,progress,phrases):
        return [{'運行':'운행','案内':'안내'}.get(s,'⁇') for _,s,_ in rows]
    assert completion._segments((a[0],'Metro（運行）-案内','일본어'),progress,retry)=='Metro （운행）-안내'
    assert completion.region_name('盛岡市','모카 시')=='모카 시'
    assert completion.region_name('盛岡市','모오카 시')=='모리오카시'
    labels=[[a[0],'花びん','일본어'],[b[0],'花びん','일본어'],[a[0],'海','일본어'],[b[0],'No.3特典','일본어']]
    tr=['花びん','花びん','바다','No.3特典']
    with patch.object(local_engine,'available',return_value=True),patch.object(local_engine,'chat',side_effect=['{"ko":"꽃병"}','{"ko":"No.4특전"}']) as model:
        completion.recover_missing(labels,tr,progress,{})
        assert tr==['꽃병','꽃병','바다','No.3特典']
        assert model.call_count==2
    print('PASS layout, crop, repeated labels, note export, exclusions, unavailable model, identifiers, numeric safety, municipality, mixed runs, isolated retry')
if __name__=='__main__':check()
