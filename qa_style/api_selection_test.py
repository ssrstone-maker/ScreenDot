"""Run the actual image confirmation dialog with temporary settings and no transport."""
import os, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox,QDialog
import lens,api_composite as edit

app=lens.app()
terra=('gpt-6.1-terra',None)
astra=('gpt-6.3-astra','high')
luna=('gpt-6-luna','none')

def trial(before,chosen=None,whole=True):
    cfg=QSettings(filename,QSettings.IniFormat)
    cfg.setValue('model','text-only-example')
    with patch.object(lens,'QSettings',return_value=cfg),patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False):
        w=lens.Lens()
    w.pic=Image.new('RGB',(120,45),'white')
    w.original=lens.pix(w.pic)
    source=None if whole else ([((0,0,70,30),'駅','일본어')],['역'],(0,set()),None,None)
    seen=[]
    def confirm(d):
        model,level=d.findChildren(QComboBox)
        seen.append((model.currentData(),level.currentData()))
        if chosen is None:
            model.setCurrentIndex(0)
            return 0
        model.setCurrentIndex(model.findData(chosen[0]))
        level.setCurrentIndex(level.findData(chosen[1]) if chosen[1] else 0)
        return 1
    with patch.object(edit,'preflight',return_value=([],'')),patch.object(w,'getKey',return_value='mock'),patch.object(edit,'Edit') as worker,patch.object(QDialog,'exec',confirm):
        edit.start(w,source,whole=whole)
        assert seen==[before],(seen,before,w.note.text())
        assert worker.return_value.start.call_count==int(chosen is not None)
        if chosen:
            body=worker.return_value.request[0]
            assert (body['model'],body.get('reasoning',{}).get('effort'))==chosen
        w.worker=None
        w.close()
    assert cfg.value('model')=='text-only-example'
    cfg.sync()
    assert edit.last_selection(cfg)==(chosen or before)

with TemporaryDirectory() as tmp:
    filename=str(Path(tmp)/'settings.ini')
    trial(terra,astra)
    trial(astra,whole=False)
    trial(astra,luna,whole=False)
    trial(luna,terra)
    trial(terra)
    for bad,expected in [('missing/high',terra),('gpt-6.3-astra/none',(astra[0],None)),(123,terra)]:
        cfg=QSettings(filename,QSettings.IniFormat)
        cfg.setValue(edit.IMAGE_SELECTION,bad)
        cfg.sync()
        trial(expected)
    print('PASS last confirmed model/effort, both modes, cancel, default, invalid setting, separate text model')
