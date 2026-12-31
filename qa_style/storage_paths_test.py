"""No real registry settings or user profiles are used by these tests."""
import os, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch,Mock
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import screen_paths as paths
import lens
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QLineEdit
from PIL import Image
from qa_style.logos import Settings

def main():
    qt=lens.app()
    with TemporaryDirectory() as tmp:
        base=Path(tmp)
        local=base/'한글 사용자'
        portable=base/'ZIP'/'app'
        old=local/'ScreenLensKO'
        old.mkdir(parents=True)
        assert paths.data_dir(local)==paths.profile(local)
        for name in ('api-usage.sqlite3','key.dpapi'):
            f=old/name
            f.write_bytes(b'placeholder')
            assert paths.data_dir(local)==old
            assert f.read_bytes()==b'placeholder'
            f.unlink()
        assert paths.model_dir(portable,local)==portable
        shared=paths.profile(local)/'LocalAI'
        for folder in (base/'Program Files'/'ScreenDot'/'Current',base/'D'/'ScreenDot'/'Current-123abc'):
            (folder/'runtime').mkdir(parents=True)
            (folder/'runtime/installed.txt').write_text('0.1.0')
            assert paths.model_dir(folder,local)==shared
        assert not shared.exists()
        cfg=Settings()
        with patch.object(lens,'QSettings',return_value=cfg),patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False):
            w=lens.Lens()
            try:
                w.result=lens.pix(Image.new('RGB',(12,8),'green'))
                target=base/'내 사진'/'결과.png'
                target.parent.mkdir()
                with patch.object(lens.QFileDialog,'getSaveFileName',return_value=(str(target),'')),patch.object(w,'exportResult',return_value=w.result):
                    w.saveResult()
                assert paths.save_folder(cfg)==target.parent
                shown=[]
                def inspect():
                    dialog=qt.activeModalWidget()
                    for field in dialog.findChildren(QLineEdit):
                        field.selectAll()
                        shown.append((field.isReadOnly(),field.selectedText(),field.toolTip()))
                    dialog.close()
                long_path=base/('한글 사용자 폴더 '*18)/'Current'
                with patch.object(paths,'APP',long_path):
                    QTimer.singleShot(30,inspect)
                    paths.show_locations(w)
                assert shown==[(True,str(p),str(p)) for p in (long_path,paths.MODELS,paths.DATA,target.parent)]
                with Image.open(target) as im:assert im.size==(12,8)
                data=target.read_bytes()
                failed=Mock()
                failed.save.return_value=False
                with patch.object(lens.QFileDialog,'getSaveFileName',return_value=(str(target),'')),patch.object(w,'exportResult',return_value=failed):
                    w.saveResult()
                assert target.read_bytes()==data and '실패' in w.note.text()
            finally:w.close()
    print('PASS storage split, legacy selection, PNG commit and failed write')

if __name__=='__main__':main()
