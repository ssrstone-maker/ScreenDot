"""No downloads, no API, no real settings. Noncommercial model opt-out."""
import os,sys
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['QT_QPA_PLATFORM']='offscreen'
from PIL import Image
from PySide6.QtWidgets import QCheckBox,QDialog
from PySide6.QtCore import QSettings
import lens,vision,pc_setup,api_typeset,api_composite,model_store,cpu_runtime
from install import build_portable

def main():
    app=lens.app()
    with TemporaryDirectory() as tmp,patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False):
        config=QSettings(str(Path(tmp)/'test.ini'),QSettings.IniFormat)
        def choose(dialog):
            box=dialog.findChild(QCheckBox)
            box.setChecked(False)
            return 1
        with patch.object(lens,'QSettings',return_value=config),patch.object(QDialog,'exec',choose):
            w=lens.Lens()
            assert w.nllbEnabled()
            w.ui.modelPolicy()
            assert not w.nllbEnabled()
            w.close()
            config.sync()
            w=lens.Lens()
            w.provider.setCurrentIndex(2)
            assert not w.nllbEnabled() and w.modelMode()=='ocr'
            d=pc_setup.Manager(w,'ocr')
            modes=[d.pick.itemData(i) for i in range(d.pick.count())]
            assert 'light' not in modes and 'precise' not in modes
            assert 'context' in modes and 'ocr' in modes
            for mode in ('context','ocr'):
                d.pick.setCurrentIndex(d.pick.findData(mode))
                assert d.mode==mode
                assert all(not n.startswith(('models/mt/','runtime/intel-')) for n,*_ in model_store.files(mode))
            d.close()
            with patch.object(w,'failed') as error,patch.object(lens.Work,'start') as start:
                w.pic=Image.new('RGB',(100,100),'white')
                w.begin()
                assert 'NLLB' in error.call_args.args[0] and not start.called
                w.pic=None
            w.close()
    worker=api_composite.Edit()
    worker.nllb=False
    seen=[]
    def mock_run(memo):
        seen.append(vision.allow_nllb.get())
        try:vision.translator()
        except ValueError:pass
        else:raise AssertionError('cached model allowed')
        with patch.object(vision,'_translator',side_effect=AssertionError('disabled')):
            assert vision.lightweight([((1,2,3,4),'明日は雨です。','일본어')],lambda _:None,False)==['明日は雨です。']
        with patch.object(vision,'lightweight',side_effect=AssertionError('disabled')),patch.object(api_typeset,'gap_candidates',return_value=[]),patch.object(api_typeset,'rescue_local_text',return_value=0):
            note=api_typeset.audit(Image.new('RGB',(100,60)),[dict(id=1,ko='',source='明日は雨です。',box=(1,2,3,4))],True,'일본어',lambda:False)
            assert 'NLLB' in note
    with patch.object(worker,'_process',mock_run):
        worker.run()
        assert seen==[False] and not worker.error and vision.allow_nllb.get(),(worker.error,seen)
    for f in ('cudnn64_9.dll','opencv_videoio_ffmpeg4120_64.dll','libiomp5md.dll','MSVCP140.dll','msvcp140-extra.dll','vcruntime140_1.dll'):
        assert not build_portable.selected('nested/'+f)
    with TemporaryDirectory() as tmp,patch.object(cpu_runtime,'MANAGED',True),patch.object(cpu_runtime,'FOLDER',Path(tmp)):
        dll=Path(tmp)/'libiomp5md.dll'
        with patch.object(cpu_runtime.ctypes,'WinDLL',side_effect=AssertionError('loaded unchecked file')):
            for data in [None,b'wrong',b'?'*cpu_runtime.SIZE]:
                if data:dll.write_bytes(data)
                try:cpu_runtime.load()
                except ValueError:pass
                else:raise AssertionError('bad binary accepted')
    print('Noncommercial model, UI, persisted policy, API recovery, integrity and build filter OK')

if __name__=='__main__':main()
