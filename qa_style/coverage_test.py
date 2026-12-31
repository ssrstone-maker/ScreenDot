"""Expected text is supplied independently of detector output. Fail on any missing region."""
import os,sys,re,time
from pathlib import Path
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import lens,vision,online,local_engine,quality
from qa_style.logos import Settings
from PySide6.QtTest import QTest
qt=lens.app()
with patch.object(lens,'QSettings',return_value=Settings()),patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False):
    w=lens.Lens()
w.inplace.setChecked(False)
w.show()
def trial(pic,expected,name,guard=None):
    w.acceptPic(pic)
    until=time.monotonic()+165
    while w.busy and time.monotonic()<until:
        qt.processEvents();time.sleep(.02)
    QTest.qWait(140)
    if w.busy or not w.result:
        print('FAIL',name,w.note.text(),flush=True)
        return False
    out=BASE/'결과 확인' if name=='포스터' else BASE/'install/before1412'
    w.result.save(str(out/('스크린닷 1.4.12 '+name+'.png')))
    if name=='포스터':
        w.side.click();QTest.qWait(180)
        w.grab().save(str(out/'스크린닷 1.4.12 비교.png'))
        w.side.click()
    print(name,w.note.text(),flush=True)
    tr=w.displayTr
    rows=w.displayRows
    a=np.asarray(lens.photo(w.result.toImage()))
    delta=(np.asarray(pic)!=a).any(2)
    norm=lambda s:re.sub('[^ぁ-ヺ一-鿿가-힣]','',s)
    for (b,s,l),t in zip(rows,tr):
        print(type(b).__name__,tuple(b),s,t,flush=True)
    errors=[]
    for source,words in expected:
        ids=[i for i,(b,s,_) in enumerate(rows) if norm(source)==norm(s)]
        if len(ids)!=1:errors.append(('ocr',source));continue
        i=ids[0]
        x,y,r,d=rows[i][0]
        if i in w.unplaced or not delta[y:d,x:r].any():errors.append(('placement',source))
        if not all(k in norm(tr[i]) for k in words.split()):errors.append(('word',source,tr[i]))
    if guard:
        x,y,r,d=guard
        if delta[y:d,x:r].any():errors.append(('art',int(delta[y:d,x:r].sum())))
    if name=='포스터' or name.startswith('poster'):
        ratio=pic.width/1000
        for label,area in [('credits',(0,1220,1000,1411)),('hair',(92,793,143,839)),('eye',(103,840,146,872))]:
            l,t,r,b=(round(v*ratio) for v in area)
            if delta[t:b,l:r].any():errors.append((label,int(delta[t:b,l:r].sum())))
    print(name,'expect',len(expected),'errors',errors,flush=True)
    return not errors
def independent():
    for n,(words,colors,scale) in enumerate([
        ([('友情','우정'),('勇気','용기'),('夏の思い出','여름 추억')],('#0d2137','white'),1.0),
        ([('未来','미래'),('過去','과거'),('冬の物語','겨울 이야기')],('#f4eaca','#1d1928'),.8),
        ([('出発','출발'),('到着','도착'),('旅の記録','여행 기록')],('#274834','#f6dd96'),1.25)]):
        bg,fg=colors
        p=Image.new('RGB',(1050,890),bg)
        pen=ImageDraw.Draw(p)
        for i in range(20):
            pen.line((0,i*60,1050,i*60-240),fill=('#346283','#cca784','#418269')[n],width=12)
        pen.ellipse((402,280,685,530),fill='#9876ab')
        for (s,_),x in zip(words,[803,160]):
            for j,c in enumerate(s):
                pen.text((x,140+335*j),c,anchor='mm',font=ImageFont.truetype('C:/Windows/Fonts/YuGothB.ttc',130),fill=fg)
        pen.text((485,735),words[2][0],anchor='mm',font=ImageFont.truetype('C:/Windows/Fonts/YuGothB.ttc',97),fill=fg)
        yield p.resize(tuple(round(i*scale) for i in p.size)),words,'separate'+str(n),tuple(round(i*scale) for i in (389,265,705,537))
try:
 with patch.object(online,'request',side_effect=AssertionError('external request')):
    w.lang.setCurrentIndex(1)
    w.styleBox.setCurrentIndex(1)
    w.hand.setChecked(False)
    w.provider.setCurrentIndex(0)
    w.remember=False
    checks=[]
    if len(sys.argv)>1:
        full=Image.open(sys.argv[1]).convert('RGB')
        expect=[('希望か','희망 인가'),('絶望か','절망 인가'),('劇場版','극장판'),('魔法少女まどかマギカ','마법소녀 마도카 마기카'),('新編叛逆の物語','신편 반역 이야기')]
        checks.append(trial(full,expect,'포스터',(160,0,841,1000)))
        if '--all' in sys.argv:
            for k in [.75,1.27]:
                checks.append(trial(full.resize((round(full.width*k),round(full.height*k))),expect,'poster'+str(k)))
    if len(sys.argv)==1 or '--all' in sys.argv:
        for args in independent():checks.append(trial(*args))
    assert all(checks),checks
finally:
    w.close()
    local_engine.shutdown()
