"""Checks for duplicate ownership, repeated text, rejected patches and zoom.
Uses the independent QA pages created by pages0.py, never an expected translation at runtime."""
import json,os,sys
from pathlib import Path
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
import numpy as np
from PIL import Image,ImageDraw
import page_flow,page_plan,coverage_log,heading_terms,lens
from qa_style.logos import Settings

root=base/'install'/'field29'
im=Image.open(root/'repeat.png').convert('RGB')
truth=json.loads((root/'truth.json').read_text('utf8'))['repeat']
rows=[]
for item in truth:
    t,b=item['top'],item['bottom']
    mask=np.asarray(im.convert('L'))[t:b]<180
    yy,xx=np.where(mask)
    q=tuple(map(int,(xx.min()-6,t+yy.min()-6,xx.max()+7,t+yy.max()+7)))
    rows.append((q,item['text'],'일본어'))

log,tok=coverage_log.start(im)
for stage in ('layout','ground'):coverage_log.rows(stage,rows)
q=rows[1][0]
partial=((q[0],q[1],(q[0]+q[2])//2,q[3]),rows[1][1][:2],'일본어')
out=page_flow.assign(im,[rows[0],partial,rows[1],rows[2]],log,lambda _:None)
assert [r[1] for r in out]==[r[1] for r in rows]
out2=page_flow.assign(im,[rows[0],rows[2]],log,lambda _:None)
assert len(out2)==3 and set(r[1] for r in out2)==set(r[1] for r in rows)
coverage_log.close(tok)
tr=['입장 무료','사진 전시회','입장 무료']
small=im.copy()
ImageDraw.Draw(small).rectangle([q[0],q[1],q[0]+10,q[1]+10],fill='black')
log,tok=coverage_log.start(im)
page_flow.verify(im,small,rows,tr,[1],[],0,0,None,log)
coverage_log.finish(rows,tr,[1],[],im,small,0)
assert [r['state'] for r in log['rows']]==['excluded','review','excluded']
coverage_log.close(tok)
log,tok=coverage_log.start(im)
fb=[1]
fixed=page_flow.verify(im,small,rows,tr,[1],fb,0,1,None,log)
assert not fb and not log['placement_review']
assert np.array_equal(np.asarray(fixed)[:250],np.asarray(im)[:250])
coverage_log.close(tok)
# A local dictionary cannot be overridden by automatic term revision.
guard=['내가 정한 단어']*3
with patch.object(heading_terms.local_engine,'available',return_value=True),patch.object(heading_terms.local_engine,'chat',side_effect=AssertionError('unexpected model call')):
    heading_terms.verify(out,guard,range(3),{s:'내가 정한 단어' for q,s,l in rows},print)
assert guard==['내가 정한 단어']*3

app=lens.app()
with patch.object(lens,'QSettings',return_value=Settings()),patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False):
    w=lens.Lens()
try:
    w.pic=im
    w.original=lens.pix(im)
    w.result=lens.pix(fixed)
    w.displayRows=out
    w.displayTr=tr
    w.applied=(0,set())
    w.unplaced=set()
    w.zoom=2
    w.side.setChecked(False)
    with patch('vision.render',side_effect=AssertionError('second rendering path')):
        w.display()
    assert w.enlarged.width()==2*im.width
    assert np.array_equal(np.asarray(lens.photo(w.exportResult().toImage())),np.asarray(fixed))
    print('PASS duplicate fragments, repeated rows, missing row recovery, partial paint detection, retry, exclusions, custom terms, zoom, export')
finally:w.close()
