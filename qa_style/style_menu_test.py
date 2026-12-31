"""Exercise all six rendering choices without sending an image or changing the user's settings."""
import os,sys
from pathlib import Path
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from qa_style.logos import Settings
from PySide6.QtTest import QTest
from PySide6.QtCore import QPoint
import lens

app=lens.app()
cfg=Settings(style=3)
with patch.object(lens,'QSettings',return_value=cfg),patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False):
    w=lens.Lens()
w.show()
QTest.qWait(30)
assert w.styleBox.currentIndex()==3
bar=w.ui.options[2][1]
for i in (0,1,2,3,4,5,0):
    root=w.ui.styleMenu()
    assert len([a for a in root.actions() if not a.isSeparator()])==4
    groups=[a for a in root.actions() if a.menu()]
    assert len(groups)==2
    leaves=[leaf for action in root.actions() if not action.isSeparator()
            for leaf in (action.menu().actions() if action.menu() else [action])]
    assert [a.data() for a in leaves]==list(range(6))
    current=w.styleBox.currentIndex()
    assert [a.data() for a in leaves if a.isChecked()]==[current]
    assert [a.isChecked() for a in groups]==[current in (2,3),current in (4,5)]
    if len(sys.argv)>1 and current==5:
        for name,menu in [('main',root),('pc',groups[0].menu()),('paid',groups[1].menu())]:
            menu.popup(QPoint(10,10))
            QTest.qWait(50)
            assert menu.grab().save(str(Path(sys.argv[1])/('styles-'+name+'.png')))
            menu.close()
    leaves[i].trigger()
    QTest.qWait(20)
    assert w.styleBox.currentIndex()==i
    assert bar.toolTip()==leaves[i].toolTip()
    assert w.wholeApi()==(i==5) and w.paidStyle()==(i>=4)
    assert w.provider.isEnabled()==(i!=5)
    assert cfg['style']==(i if i<4 else 3)
    root.deleteLater()
w.close()
print('PASS six menu actions, groups, checked state, saved IDs and whole API engine lock')
