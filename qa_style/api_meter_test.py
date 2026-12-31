"""No external credentials or network. Drive the same confirmation dialogs as the desktop."""
import json, os, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch,MagicMock
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qa_style.logos import Settings
import lens,api_meter as meter,online,api_composite as edit
from PIL import Image,ImageDraw,ImageChops
from PySide6.QtWidgets import QDialog,QLabel,QPlainTextEdit,QTableWidget,QPushButton,QComboBox

a=lens.app()
def wait(w):
    for _ in range(600):
        a.processEvents()
        if not w.busy:return
        time.sleep(.01)
    raise AssertionError('timeout')
with TemporaryDirectory() as td,patch.object(meter.ssl,'create_default_context'),patch.object(meter,'DB',Path(td)/'mock.db'),patch.object(meter.http.client,'HTTPSConnection') as fake,patch.object(lens,'QSettings',return_value=Settings()),patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False):
    w=lens.Lens()
    w.getKey=lambda:'sk-mock-private'
    conn=fake.return_value
    response=conn.getresponse.return_value;response.status=200
    rows=[((0,0,60,30),'旅行案内','일본어'),((60,0,80,30),'除外','일본어')]
    resp=dict(status='completed',output=[dict(type='message',content=[dict(type='output_text',text=json.dumps({'lines':['여행 안내']}))])],usage=dict(total_tokens=100,input_tokens=70,output_tokens=30,input_tokens_details=dict(cached_tokens=10)))
    response.read.return_value=json.dumps(resp).encode()
    lines,u=online.request(rows[:1],w.getKey(),w.model)
    assert lines==['여행 안내'] and u.receipt['cost']==.0002105 and u.receipt['used']['cached']==10
    assert conn.request.call_args.args[1]=='/v1/responses'
    pic=w.pic=Image.new('RGB',(120,60),'white')
    ImageDraw.Draw(pic).text((6,7),'Travel',fill='black')
    w.original=w.result=lens.pix(pic);w.applied=(0,{1});w.displayRows=rows;w.displayTr=['여행 안내','제외']
    w.rowKey=w.sourceKey();w.cacheKey=(w.rowKey,0)
    w.unplaced={0};w.checkNeeded=set();w.controls(False)
    p=edit.plan(pic,rows,w.displayTr,*w.applied)
    assert '除外' not in str(p['work']) and '여행 안내' in str(p['work'])
    region=dict(id=0,source='旅行案内',ko='여행 안내',ink='#000000',outline='',bold=True,vertical=False,
                angle=0,left=0,top=0,right=500,bottom=500)
    result=dict(status='completed',output=[dict(type='message',content=[dict(type='output_text',text=json.dumps({'regions':[region]}))])],
                usage=dict(input_tokens=300,output_tokens=500,input_tokens_details=dict(cached_tokens=0)))
    response.read.return_value=json.dumps(result).encode()
    def choices(d):
        models,strength=d.findChildren(QComboBox)
        assert models.currentData()=='gpt-6.1-terra' and strength.currentData() is None
        assert [models.itemData(i) for i in range(models.count())]==[
            'gpt-6-luna','gpt-6.1-terra','gpt-6.2-sol','gpt-6.3-astra']
        for i in range(models.count()):
            models.setCurrentIndex(i)
            model=models.currentData()
            options=[None,'low','medium','high','xhigh','max']
            if i in (0,1):options.insert(1,'none')
            assert [strength.itemData(j) for j in range(strength.count())]==options
            for j,level in enumerate(options):
                strength.setCurrentIndex(j)
                body,sz,detail=d.request
                assert body['model']==model and body.get('reasoning')==({'effort':level} if level else None)
                assert detail==('original' if i==3 else 'auto')
                fee=meter.money(meter.amount(d.expected,meter.rates(model,w.prices)))
                assert any(fee in l.text() for l in d.findChildren(QLabel))
        models.setCurrentIndex(0);strength.setCurrentIndex(1)
        models.setCurrentIndex(2)
        assert strength.currentData() is None and 'reasoning' not in d.request[0]
        return 0
    with patch.object(QDialog,'exec',choices):w.paidEdit()
    assert len(meter.records())==1 and fake.call_count==1
    def consent(d):
        labels=' '.join(l.text() for l in d.findChildren(QLabel))
        assert 'US$' in labels and '토큰' in labels
        return 1
    def correct(d):
        grid=d.findChild(QTableWidget)
        if grid is None:return consent(d)
        buttons={b.text():b for b in d.findChildren(QPushButton)}
        apply=buttons['적용']
        before=conn.request.call_count
        for col,bad in [(1,'여행 □'),(1,'여행 援'),(1,'\ufffd'),(2,'5,0,121,30'),(2,'0,0,0,1'),(3,'#ffeezz'),(4,'unknown')]:
            item=grid.item(0,col)
            prev=item.text()
            item.setText(bad)
            assert not apply.isEnabled()
            buttons['다시 그리기'].click()
            assert not apply.isEnabled(),bad
            item.setText(prev)
            buttons['다시 그리기'].click()
            assert apply.isEnabled(),grid.item(0,5).text()
        grid.item(0,2).setText('5,0,61,30')
        buttons['다시 그리기'].click()
        assert apply.isEnabled() and '자동 재배치' in grid.item(0,5).text()
        grid.item(0,1).setText('여행')
        buttons['다시 그리기'].click()
        assert apply.isEnabled() and conn.request.call_count==before
        return 1
    with patch.object(QDialog,'exec',correct):
        w.paidEdit();wait(w)
    assert w.displayTr[0]=='여행'
    assert conn.request.call_args.args[1]=='/v1/responses',w.note.text()
    body=json.loads(conn.request.call_args.args[2])
    assert body['store']==False and body['input'][0]['content'][0]['image_url'].startswith('data:image/png;base64,')
    rgb=lens.photo(w.exportResult().toImage())
    assert rgb.size==pic.size and ImageChops.difference(pic,rgb).getbbox() and rgb.getpixel((61,5))==(255,255,255),w.note.text()
    assert not w.unplaced and meter.records()[0]['cost']==.0028
    assert body['text']['format']['strict'] and meter.records()[0]['expected']['image']>0
    with patch.object(QDialog,'exec',side_effect=[1,0]):
        w.paidEdit();wait(w)
    assert '유지' in w.note.text()
    response.status=429
    with patch.object(QDialog,'exec',return_value=1):
        w.paidEdit();wait(w)
    assert '429' in w.note.text() and meter.records()[0]['cost'] is None
    response.status=200;response.read.return_value=b'{"usage":{"input_tokens":4,"output_tokens":1}}'
    try:online.request(rows,w.getKey(),w.model)
    except ValueError:pass
    else:raise AssertionError()
    assert meter.records()[0]['used']['total']==5 and meter.records()[0]['status']=='응답 해석 실패'
    conn.request.side_effect=TimeoutError()
    try:online.request(rows,w.getKey(),w.model)
    except ValueError:pass
    else:raise AssertionError()
    assert len(meter.records())==6 and meter.records()[0]['cost'] is None
    assert not any(s in json.dumps(meter.records(),ensure_ascii=False) for s in (w.getKey(),'旅行案内','여행 안내','data:image'))
    def logs(d):
        s=d.findChild(QPlainTextEdit).toPlainText()
        assert '합성' in s and '번역' in s and '429' in s and '미확인' in s
        return 0
    with patch.object(QDialog,'exec',logs):w.costs()
    w.result=None;w.applied=None
    w.provider.setCurrentIndex(0)
    w.cache={w.sourceKey():rows,(w.sourceKey(),0):['여행 안내','제외']}
    w.controls(False)
    assert w.editSource() and not w.ui.paid.isHidden()
    w.loop=True
    assert not w.editSource()
    w.loop=False
    with patch.object(w,'getKey',return_value=''),patch.object(w,'setup',return_value=0),patch.object(QDialog,'exec',consent):
        w.paidEdit()
        assert len(meter.records())==6
    custom={w.model:[3,8,1,0]}
    assert meter.amount(meter.counts(100,0,40,10),meter.rates(w.model,custom))==.00060
    assert meter.amount(meter.actual(dict(input_tokens=13,output_tokens=30),True),meter.rates(w.model)) is None
    token=online.confirmed.set((online.prepare(rows,w.model),custom))
    try:
        try:online.request(rows[:1],w.getKey(),w.model)
        except ValueError as error:assert '변경' in str(error)
        else:raise AssertionError()
    finally:online.confirmed.reset(token)
    assert len(meter.records())==6
    # Exercise both entry points from a blank window, with all transport mocked.
    import vision,page_flow
    w.reset();w.show();a.processEvents()
    w.remember=True;w.lang.setCurrentIndex(1)
    w.lastArea=lens.QRect(0,0,120,60)
    saved=w.styleBox.currentIndex()
    w.ui.whole.click()
    assert w.wholeApi() and not w.provider.isEnabled() and not w.autoBtn.isEnabled()
    w.toggleLoop();assert not w.loop
    w.ui.whole.click();assert w.styleBox.currentIndex()==saved
    w.ui.whole.click()
    conn.request.side_effect=None
    response.read.return_value=json.dumps(result).encode()
    with patch.object(vision,'ocr',side_effect=AssertionError('local OCR')) as ocr,patch.object(page_flow,'render',side_effect=AssertionError('local render')) as render:
        with patch.object(QDialog,'exec',choices):
            w.acceptPic(pic);wait(w)
        assert w.result is None and len(meter.records())==6 and w.translate.isVisible()
        def choose_sol(d):
            if not d.findChild(QTableWidget):
                models,strength=d.findChildren(QComboBox)
                models.setCurrentIndex(models.findData('gpt-6.2-sol'))
                strength.setCurrentIndex(strength.findData('high'))
            return consent(d)
        usage=dict(result['usage'],output_tokens_details={'reasoning_tokens':110})
        response.read.return_value=json.dumps(dict(result,usage=usage)).encode()
        with patch.object(QDialog,'exec',choose_sol):
            w.translate.click();wait(w)
        assert w.result and w.gallery and len(meter.records())==7,w.note.text()
        assert not ocr.called and not render.called
        assert meter.records()[0]['kind']=='전체 번역·합성'
        record=meter.records()[0]
        assert record['model']=='gpt-6.2-sol' and record['effort']=='high'
        assert record['reasoning_tokens']==110 and record['cost']==.0056
        assert json.loads(conn.request.call_args.args[2])['reasoning']=={'effort':'high'}
        assert 'Japanese' in json.loads(conn.request.call_args.args[2])['instructions']
        assert lens.photo(w.exportResult().toImage()).getpixel((90,35))==(255,255,255)
        w.reset()
        with patch.object(QDialog,'exec',return_value=1):w.history()
        assert w.result and w.wholeApi() and len(meter.records())==7
    w.reset();w.lang.setCurrentIndex(2);w.styleBox.setCurrentIndex(lens.API_COMPOSE)
    w.provider.setCurrentIndex(1)
    assert w.provider.isEnabled() and not w.typeBtn.isEnabled()
    text_response=dict(resp,output=[dict(type='message',content=[dict(type='output_text',text=json.dumps({'lines':['여행 안내']}))])])
    response.read.side_effect=[json.dumps(text_response).encode(),json.dumps(result).encode()]
    with patch.object(vision,'ocr',return_value=[((0,0,60,30),'Travel guide','영어')]) as ocr,patch.object(page_flow,'render',side_effect=AssertionError('local render')) as render,patch.object(lens.QMessageBox,'exec',return_value=lens.QMessageBox.Yes):
        with patch.object(QDialog,'exec',return_value=0):
            w.acceptPic(pic);wait(w)
        assert not w.result and len(meter.records())==8 and meter.records()[0]['kind']=='번역',w.note.text()
        with patch.object(QDialog,'exec',consent):
            w.begin();wait(w)
        assert w.result and not render.called and ocr.call_count==1,w.note.text()
        assert len(meter.records())==9 and meter.records()[0]['kind']=='합성'
        assert '여행 안내' in json.loads(conn.request.call_args.args[2])['instructions']
        assert lens.photo(w.exportResult().toImage()).getpixel((90,35))==(255,255,255)
        w.reset();w.provider.setCurrentIndex(2)
        response.read.side_effect=[json.dumps(result).encode()]
        with patch.object(vision,'lightweight',return_value=['여행 안내']),patch.object(QDialog,'exec',consent):
            w.acceptPic(pic);wait(w)
        assert w.result and not render.called and len(meter.records())==10 and meter.records()[0]['kind']=='합성',w.note.text()
    print('PASS startup, direct edit, history, cancel, API text + image, retry without duplicate billing, local + image')
    # Uncertain background removal still draws the translation. Only an
    # invalid edit should need partial delivery.
    w.reset();w.ui.whole.click()
    assert w.wholeApi()
    mixed=[dict(region,id=40),dict(region,id=7,left=550,right=990,top=600,bottom=970,ko='추가 설명')]
    response.read.side_effect=[json.dumps(dict(result,output=[dict(type='message',content=[
        dict(type='output_text',text=json.dumps({'regions':mixed}))])])).encode()]
    with patch.object(QDialog,'exec',side_effect=[1,0]):
        w.acceptPic(pic);wait(w)
    assert w.apiDraft and not w.result and not w.ui.draft.isHidden()
    calls=conn.request.call_count
    def partial_review(d):
        d.show();a.processEvents()
        grid=d.findChild(QTableWidget)
        assert '불확실' in grid.item(1,5).text()
        buttons={b.text():b for b in d.findChildren(QPushButton)}
        assert buttons['적용'].isEnabled()
        grid.item(1,3).setText('bad')
        buttons['다시 그리기'].click()
        assert grid.currentRow()==1 and '글자색' in grid.item(1,5).text()
        assert buttons['부분 적용'].isEnabled() and buttons['부분 적용'].isVisible()
        zoom=d.findChild(QComboBox)
        for z in (1,2,0):
            zoom.setCurrentIndex(z)
            buttons['원본'].click();buttons['합성본'].click()
        grid.item(0,1).setText('여행')
        assert not buttons['부분 적용'].isEnabled()
        buttons['다시 그리기'].click()
        buttons['부분 적용'].click()
        return d.result()
    with patch.object(QDialog,'exec',partial_review):w.ui.draft.click()
    assert w.result and w.unplaced=={1} and w.checkNeeded=={0}
    assert w.displayTr==['여행','추가 설명'] and '추가 설명' in w.caption.text()
    assert w.exportResult().height()>pic.height
    with patch.object(QDialog,'exec',return_value=0):w.reviewApi()
    assert w.displayTr[0]=='여행' and conn.request.call_count==calls
    def all_failed(d):
        grid=d.findChild(QTableWidget)
        buttons={b.text():b for b in d.findChildren(QPushButton)}
        grid.item(0,3).setText('bad')
        buttons['다시 그리기'].click()
        assert buttons['부분 적용'].text()=='하단에 적용'
        return 2
    with patch.object(QDialog,'exec',all_failed):w.reviewApi()
    assert w.unplaced=={0,1} and w.exportResult().height()>pic.height
    assert lens.photo(w.result.toImage()).tobytes()==pic.tobytes()
    def fresh_review(d):
        buttons={b.text():b for b in d.findChildren(QPushButton)}
        grid=d.findChild(QTableWidget)
        for i in (0,1):grid.item(i,3).setText('#000000')
        buttons['원본 재검출'].click()
        assert grid.item(0,2).text()=='5,4,48,24',grid.item(0,2).text()
        assert grid.item(1,2).text()=='0,0,0,0'
        assert '위치 확인' in grid.item(1,5).text()
        grid.item(1,2).setText('65,30,112,54')
        buttons['다시 그리기'].click()
        buttons['복원 배경'].click()
        assert buttons['적용'].isEnabled()
        return 1
    with patch('source_map.detect',return_value=[((5,4,48,24),['旅行案内'])]),patch.object(QDialog,'exec',fresh_review):
        w.reviewApi()
    assert not w.unplaced and lens.photo(w.result.toImage()).tobytes()!=pic.tobytes()
    assert conn.request.call_count==calls
    w.reset()
    assert w.apiDraft is None and w.ui.draft.isHidden()
    # An unchanged credit 6px tall must survive at pixel fidelity. Dim
    # antialiased strokes need no matching outline against a dark panel.
    sample=Image.new('RGB',(320,80),'#484348')
    pen=ImageDraw.Draw(sample)
    pen.text((8,4),'Small type notice',fill='#C7C7CB')
    pen.text((6,27),'CREDIT',fill='#57C2B3')
    notice=dict(region,box=(4,4,144,16),ko='안내문',ink='#FFFFFF',outline='#484348')
    logo=dict(region,box=(4,29,73,35),source='CREDIT',ko='CREDIT')
    painted,issues=edit.typeset.compose(sample,[notice,logo],[])
    assert not issues and painted.crop(logo['box']).tobytes()==sample.crop(logo['box']).tobytes()
    assert painted.crop(notice['box']).tobytes()!=sample.crop(notice['box']).tobytes()
    # A clipped final stroke on a bright banner should be recovered, but
    # never extend the removal area into the next protected word.
    banner=Image.new('RGB',(320,80),'#EFFF00')
    pen=ImageDraw.Draw(banner)
    pen.text((15,19),'January 25',fill='#E93200')
    pen.rectangle((207,17,218,31),fill='#E93200')
    pen.rectangle((219,17,219,31),fill='#EDB000')
    date=dict(region,box=(10,10,213,40),ink='#E93200',auto_margin=True)
    painted,issues=edit.typeset.compose(banner,[date],[])
    assert not issues and painted.getpixel((218,19))==banner.getpixel((0,0))
    assert painted.getpixel((219,19))==banner.getpixel((0,0))
    guarded,issues=edit.typeset.compose(banner,[date],[(216,12,234,34)])
    assert not issues and guarded.getpixel((218,19))==banner.getpixel((218,19))
    # A paid layout must carry actual alignment and physical line breaks.
    import numpy as np
    ts=edit.typeset
    plan=ts.request_plan(pic,'일본어',None,'gpt-6.3-astra','high')[0]
    spec=plan['text']['format']['schema']['properties']['regions']['items']
    assert {'align','role'}<=set(spec['required']) and plan['reasoning']=={'effort':'high'}
    item=dict(region,role='caption',align='left',ko='첫 줄\n두 번째 줄입니다')
    def parse_one(row):
        data=dict(status='completed',output=[dict(type='message',content=[dict(
            type='output_text',text=json.dumps({'regions':[row]}))])])
        return ts.parse(data,dict(whole=True,size=pic.size))[0]
    assert parse_one(item)['ko']==item['ko']
    corrected=parse_one(dict(item,align='invalid'))
    assert corrected['align']=='center' and corrected['ko']==item['ko'] and corrected['warnings']
    for align in ('left','right','center'):
        layer=ts.lettering(dict(item,align=align),230,54)
        alpha=np.asarray(layer)[:,:,3]
        runs=np.flatnonzero(np.diff(np.r_[False,alpha.any(1),False])).reshape(-1,2)
        assert len(runs)==2
        edges=[np.flatnonzero(alpha[y:b].any(0)) for y,b in runs]
        shift=edges[0][0]-edges[1][0]
        if align=='left':assert abs(shift)<4
        if align=='right':assert abs(edges[0][-1]-edges[1][-1])<4
        if align=='center':assert 4<shift<layer.width*.45
    grouped='※첫째 ※둘째 ※세 번째 공지입니다'
    assert ts.fixed_lines(dict(item,rows=2,ko=grouped),grouped)==['※첫째 ※둘째','※세 번째 공지입니다']
    # White-backed lettering crosses a coloured ribbon. A protected credit
    # immediately underneath must stay unchanged, including at the edge.
    badge=Image.new('RGB',(240,100),'#292727')
    pen=ImageDraw.Draw(badge)
    pen.rectangle((5,5,226,84),fill='white')
    pen.rectangle((18,37,209,51),fill='#EF9C85')
    pen.rectangle((34,28,39,57),fill='#292727')
    pen.rectangle((124,62,165,67),fill='#0088AA')
    badge_text=dict(region,role='logo',align='center',ko='봄',box=(20,24,215,62),
                    auto_margin=True,ink='#292727',outline='#FFFFFF')
    painted,issues=ts.compose(badge,[badge_text],[(120,62,170,70)])
    assert not issues and painted.getpixel((35,42))==(239,156,133)
    assert painted.getpixel((35,30))==(255,255,255)
    assert painted.crop((120,62,170,70)).tobytes()==badge.crop((120,62,170,70)).tobytes()
    print('PASS alignment, multiline notices, logo ribbon, protected subtitle')
    # Exercise the mixed-font path on the paid worker thread and the same
    # region on redraw. Nothing in this test requires credentials or a network.
    import completion,pc_specs
    sample=Image.new('RGB',(490,128),'white')
    pen=ImageDraw.Draw(sample)
    pen.text((16,14),'ABC',font=ts.face(32,True),fill='#263238')
    pen.text((16,74),'DEF',font=ts.face(30,True),fill='#263238')
    pen.ellipse((385,12,413,44),fill='#44B300')
    pen.ellipse((470,100,484,118),fill='#FF0000')
    emoji=dict(region,source='旅行🌏\n準備',ko='여행 준비🌏\n예약 완료‼️',ink='#263238',
               left=15,top=40,right=891,bottom=910,role='title',align='left')
    # The fallback chain must work for various symbols, not only the ones
    # in any single screenshot. Keep complex sequences together on wrap.
    assert list(ts.clusters('나👩‍👧✂️'))==['나','👩‍👧','✂️']
    for suffix in ('🎨🐕','🚗🌙','🎁💚','👩‍👧','♬✂️','🦊‼️','🌸🍎'):
        assert ts.printable('테스트'+suffix)=='테스트'+suffix
        rendered=ts.lettering(dict(emoji,ko='예약 '+suffix),320,58)
        assert rendered.getbbox()
    assert 'U+10FFFD' in ts.printable('내용\U0010fffd')
    response.read.side_effect=[json.dumps(dict(result,output=[dict(type='message',content=[
        dict(type='output_text',text=json.dumps({'regions':[emoji]}))])])).encode()]
    calls=conn.request.call_count
    w.reset()
    if not w.wholeApi():w.ui.whole.click()
    with patch.object(ts,'gap_candidates',return_value=[]),patch.object(QDialog,'exec',return_value=1):
        w.acceptPic(sample);wait(w)
    assert w.result and not w.unplaced and w.displayTr==[emoji['ko']],w.note.text()
    assert conn.request.call_count==calls+1
    actual=lens.photo(w.exportResult().toImage())
    assert actual.getpixel((477,108))==sample.getpixel((477,108))
    assert np.ptp(np.asarray(actual).astype(int),axis=2)[:100,:420].max()>100
    with patch.object(QDialog,'exec',return_value=1):w.reviewApi()
    assert conn.request.call_count==calls+1 and not w.unplaced
    notes=completion.append_notes(sample,[(0,'추가 안내 🍎')])
    assert np.ptp(np.asarray(notes)[sample.height+10:].astype(int),axis=2).max()>100
    missing=ts.parse(dict(status='completed',output=[dict(type='message',content=[dict(
        type='output_text',text='{"regions":[]}')])]),p)
    ts.audit(pic,missing,False,'일본어',lambda:False)
    assert [a['id'] for a in missing]==[0] and missing[0]['ko']=='여행 안내'
    assert not ts.compose(pic,missing,p['protect'])[1]
    # Independent OCR should look only at uncovered rows. A missing local
    # model must not prevent using a complete paid response.
    first=dict(region,box=(4,4,160,55),ko='기존 번역',ink='#263238')
    recovered=[first.copy()]
    with patch.object(pc_specs,'advice',return_value=''),patch.object(vision,'boxes',
            return_value=[first['box'],(5,65,175,119)]),patch.object(vision,'read',
            return_value=('営業時間',.99)) as reader,patch.object(vision,'lightweight',
            return_value=['영업시간']),patch.object(Path,'is_file',return_value=True):
        ts.audit(sample,recovered,True,'일본어',lambda:False)
        assert reader.call_count==2 and len(recovered)==2
        assert recovered[0]['ko']==first['ko'] and recovered[1]['ko']=='영업시간'
        assert not ts.compose(sample,recovered,[])[1]
    with patch.object(pc_specs,'advice',return_value=''),patch.object(Path,'is_file',return_value=False):
        assert '모델 없음' in ts.audit(sample,recovered,True,'일본어',lambda:False)
        assert recovered[0]['ko']==first['ko']
    w.reset()
    print('PASS mixed fonts, symbols, worker, export, redraw, missing API rows, local cross-check')
    # A failed row uses its original index in a non-contiguous selection.
    from types import SimpleNamespace
    w.pic=pic;w.original=lens.pix(pic)
    draft=SimpleNamespace(whole=False,regions=[dict(notice,id=2),dict(notice,id=0)],
        source=(rows+[rows[0]],['a','제외','b'],(0,{1}),'key',('key',0)))
    edit.deliver(w,draft,w.original,{0:'실패'},'test',False)
    assert w.unplaced=={2} and w.checkNeeded=={0} and '[3]' in w.caption.text()
    assert conn.request.call_count==calls+1   # Only the single mocked mixed-script request.
    print('PASS partial apply, zoom, local reopen, export, protected credits, small captions, selected IDs')
    w.close()
    print('PASS mock receipts, image edit, exclusion, preview, cancel, apply, export, HTTP, malformed, timeout, privacy, log UI')
