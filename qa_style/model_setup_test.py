"""Exercise the installation UI and recovery paths without contacting model hosts."""
import os,sys,time,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtTest import QTest
import lens,pc_setup,model_store as m
from qa_style.logos import Settings

def wait(dialog):
    limit=time.monotonic()+8
    while dialog.job and time.monotonic()<limit:
        QTest.qWait(25)
    assert not dialog.job

def test():
    app=lens.app()
    name='models/first.bin'
    nextfile='models/next.bin'
    data={name:b'local',nextfile:b'new'}
    pack={n:('https://invalid',hashlib.sha256(b).hexdigest()) for n,b in data.items()}
    sizes={n:[len(b)] for n,b in data.items()}
    requests=[]
    def download(task,target,url,n):
        requests.append(n)
        target.write_bytes(data[n])
    def suspend(task,target,url,n):
        target.write_bytes(b'incomplete')
        while True:
            task.check()
            time.sleep(.01)
    settings=Settings()
    with TemporaryDirectory() as t, patch.object(m,'ROOT',Path(t)),patch.dict(m.PACKS,{'light':pack}),patch.dict(m.META,sizes),patch.object(lens,'QSettings',return_value=settings),patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False):
        (m.ROOT/'install').mkdir()
        old=m.ROOT/'old'
        (old/'models').mkdir(parents=True)
        (old/name).write_bytes(data[name])
        w=lens.Lens()
        w.show()
        w.provider.setCurrentIndex(2)
        assert w.ui.setup.isVisible()
        d=pc_setup.Manager(w,'light')
        d.show()
        assert d.missing and d.go.isEnabled()
        d.start('import',old)
        wait(d)
        assert m.inventory('light')==([nextfile],3,3)
        with patch.object(m.Install,'download',suspend):
            d.go.click()
            QTest.qWait(100)
            d.close()
            wait(d)
            assert d.isVisible() and not list(m.ROOT.rglob('*.part'))
            assert not (m.ROOT/nextfile).exists()
        with patch.object(m.Install,'download',download):
            d.go.click()
            wait(d)
            assert not d.missing and d.go.isEnabled()
            d.checkBtn.click()
            wait(d)
            d.go.click()
            assert d.result()==pc_setup.QDialog.Accepted
            m.Install('light',lambda *_:None,lambda:False).run('install')
            assert requests==[nextfile]
        w.usePC('light')
        w.ui.refreshModels()
        assert settings['localProvider']=='light' and not w.ui.setup.isVisible()
        settings['homeGuide']='0'
        w.close()
        w=lens.Lens()
        w.show()
        assert w.provider.currentIndex()==2 and not w.ui.guide.isVisible()
        (m.ROOT/name).write_bytes(b'wrong')
        d=pc_setup.Manager(w,'light')
        d.show()
        d.go.click()
        wait(d)
        assert not d.go.isEnabled() and '덮어쓰지' in d.message.text()
        assert (m.ROOT/name).read_bytes()==b'wrong' and (old/name).read_bytes()==data[name]
        d.close()
        w.close()
    print('Model manager lifecycle OK')

if __name__=='__main__':test()
