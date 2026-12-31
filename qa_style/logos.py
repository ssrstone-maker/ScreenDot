"""Offline logo switch regression. Run with ScreenLens/runtime/python.exe -B."""
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ['QT_QPA_PLATFORM']='offscreen'
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))

import numpy as np
from PIL import Image,ImageDraw
import lens,lettering,online,print_regions,vision


class Settings(dict):
    value=dict.get
    setValue=dict.__setitem__


def example():
    regular=(27,16,277,82)
    logo=print_regions.Logo([(20,100,280,165),(50,165,250,192)],'春の公園','冬の空')
    rows=[[regular,'旅行案内','일본어'],
          [vision.Caption(logo,'title'),logo.title,'일본어'],
          [vision.Caption(logo,'subtitle'),logo.subtitle,'일본어']]
    picture=Image.new('RGB',(310,215),'white')
    pen=ImageDraw.Draw(picture)
    pen.line((4,94,302,94),fill='#ab6632',width=2)
    pen.rectangle((290,100,305,192),fill='#74b49b')
    for xy,s,n,c in [((151,49),'旅行案内',49,'#2b3973'),
                     ((96,132),'春の',49,'#232020'),
                     ((196,132),'公園',49,'#a06d18'),
                     ((144,178),logo.subtitle,22,'#282828')]:
        f=lettering.face(n,lettering.choose('Noto Sans KR',700,s))
        l,t,r,b=f.getbbox(s)
        pen.text((xy[0]-(l+r)/2,xy[1]-(t+b)/2),s,font=f,fill=c)
    return picture,rows


def wait(w):
    until=time.monotonic()+25
    while w.busy and time.monotonic()<until:
        app.processEvents()
        time.sleep(.01)
    app.processEvents()
    assert not w.busy and w.result is not None,w.note.text()


def pixels(q):
    return np.asarray(lens.photo(q.toImage()))


def run():
    picture,rows=example()
    original=np.asarray(picture)
    source=[r[1] for r in rows]
    mapping=dict(zip(source,['여행 안내','봄의 공원','겨울 하늘']))
    sent,shown=[],[]
    allow=True
    def ask(dialog):
        shown.append(dialog.detailedText())
        return lens.QMessageBox.Yes if allow else lens.QMessageBox.Cancel
    def request(batch,key,model):
        texts=[r[1] for r in batch]
        sent.append(texts)
        return [mapping[t] for t in texts],10
    settings=Settings()
    cb=Mock()
    with TemporaryDirectory() as directory, ExitStack() as scope:
        scope.enter_context(patch.object(lens,'QSettings',return_value=settings))
        scope.enter_context(patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False))
        scope.enter_context(patch.object(lens.Lens,'getKey',return_value='sk-test-only'))
        scope.enter_context(patch.object(lens.QMessageBox,'exec',new=ask))
        scope.enter_context(patch.object(lens.QApplication,'clipboard',return_value=cb))
        scope.enter_context(patch.object(online.http.client,'HTTPSConnection',side_effect=AssertionError('network')))
        scope.enter_context(patch.object(online,'request',side_effect=request))
        ocr=scope.enter_context(patch.object(vision,'ocr',return_value=rows))
        w=lens.Lens()
        def exports():
            expected=pixels(w.result)
            cb.reset_mock()
            w.copyResult()
            cb.setPixmap.assert_called_once()
            assert np.array_equal(pixels(cb.setPixmap.call_args.args[0]),expected)
            path=Path(directory)/'result.png'
            with patch.object(lens.QFileDialog,'getSaveFileName',return_value=(str(path),'PNG')):
                w.saveResult()
            with Image.open(path) as png:
                assert np.array_equal(np.asarray(png.convert('RGB')),expected)
            assert w.zoom==0
            w.toggle()
            w.toggle()
            app.processEvents()
            assert w.zoom==2 and w.enlarged.size()==w.result.size()*2
            enlarged=pixels(w.enlarged)
            w.toggle()
            return expected,enlarged
        try:
            w.inplace.setChecked(False)
            w.provider.setCurrentIndex(1)
            assert w.logoBox.currentIndex()==0
            w.logoBox.setCurrentIndex(2)
            w.show()
            app.processEvents()
            w.acceptPic(picture)
            wait(w)
            assert sent==[source[:1]],sent
            assert len(shown)==1 and source[0] in shown[0] and not any(t in shown[0] for t in source[1:]),shown
            assert not w.caption.isVisible()
            off,large_off=exports()
            assert np.array_equal(off[94:],original[94:])
            assert np.any(off[:94]!=original[:94])
            print('PASS logo off excludes text from prompt, request, copy and PNG')

            allow=False
            w.logoBox.setCurrentIndex(0)
            wait(w)
            assert len(shown)==2 and source[0] not in shown[-1] and all(t in shown[-1] for t in source[1:]),shown
            assert sent==[source[:1]] and np.array_equal(pixels(w.result),off)
            assert w.logoBox.currentIndex()==2 and int(settings['logoMode'])==2
            print('PASS cancelling a partial API request preserves the previous image')

            allow=True
            w.logoBox.setCurrentIndex(0)
            wait(w)
            assert sent==[source[:1],source[1:]],sent
            inline,large_inline=exports()
            assert np.array_equal(inline[:100],off[:100]) and np.array_equal(inline[:,280:],off[:,280:])
            assert np.any(inline[100:165]!=off[100:165]) and np.any(inline[165:192]!=off[165:192])
            assert np.any(large_inline[200:384]!=large_off[200:384])
            print('PASS inline logo translates title and subtitle only, including copy, PNG and zoom')

            for mode in (1,2,0):
                w.logoBox.setCurrentIndex(mode)
                wait(w)
                normal,large=exports()
                assert np.array_equal(normal,inline if mode==0 else off)
                assert np.array_equal(large,large_inline if mode==0 else large_off)
                if mode==1:
                    assert w.caption.isVisible() and all(mapping[t] in w.caption.text() for t in source[1:])
                elif mode==2:
                    assert not w.caption.isVisible()
            w.styleBox.setCurrentIndex(1)
            wait(w)
            assert np.any(pixels(w.result)[100:192]!=off[100:192])
            assert len(shown)==3 and len(sent)==2 and ocr.call_count==1,(shown,sent,ocr.call_count)
            print('PASS caption and original retain logo art, no repeat OCR, permission or API call')
            with patch('phrase_picker.pick',side_effect=[{0},{0,1,2},None,set()]):
                w.choosePhrases()
                wait(w)
                custom=pixels(w.result)
                assert np.array_equal(custom[:100],original[:100])
                assert np.any(custom[100:192]!=original[100:192])
                for _ in range(2):
                    w.choosePhrases()
                    wait(w)
                    assert np.array_equal(pixels(w.result),original)
                w.choosePhrases()
                wait(w)
                assert np.any(pixels(w.result)[:94]!=original[:94])
                assert np.any(pixels(w.result)[100:192]!=original[100:192])
            assert len(shown)==3 and len(sent)==2 and ocr.call_count==1
            print('PASS phrase inclusion, exclusion, cancellation and restore all use cached translations')
            w.reset()
            w.logoBox.setCurrentIndex(2)
            ocr.return_value=rows[1:]
            w.acceptPic(picture)
            wait(w)
            assert np.array_equal(pixels(w.result),original)
            assert len(shown)==3 and len(sent)==2 and ocr.call_count==2
            print('PASS logo-only page in off mode sends nothing and preserves all pixels')
        finally:
            w.close()


if __name__=='__main__':
    app=lens.app()
    assert app.platformName()=='offscreen'
    run()
