"""Keep installed model packages outside the replaceable application tree."""
from pathlib import Path
import os

APP = Path(__file__).resolve().parent
LOCAL = Path(os.environ['LOCALAPPDATA'])
def profile(local):
    return local/'Small Lizard Studio'/'ScreenDot'

def data_dir(local):
    # Do not duplicate a saved key, copy the whole old directory or migrate a
    # live SQLite database while the older application may still be using it.
    old = local/'ScreenLensKO'
    new = profile(local)
    for candidate in (new,old):
        if any((candidate/item).is_file() for item in ('api-usage.sqlite3','key.dpapi')):
            return candidate
    return new

def model_dir(app,local):
    # Source checkouts and ZIP distributions keep their existing portable layout.
    if (app/'runtime/installed.txt').is_file() or (app/'ScreenDot.install').is_file():
        return profile(local)/'LocalAI'
    return app

DATA = data_dir(LOCAL)
MODELS = model_dir(APP,LOCAL)
INSTALLED = MODELS != APP

def save_folder(settings):
    from PySide6.QtCore import QStandardPaths
    last = settings.value('pngFolder','')
    if isinstance(last,str) and last:
        try:
            if Path(last).is_absolute() and Path(last).is_dir():return Path(last)
        except OSError:pass
    pictures=QStandardPaths.writableLocation(QStandardPaths.PicturesLocation)
    base=Path(pictures) if pictures else Path.home()
    return base if base.is_dir() else Path.home()

def show_locations(host):
    from PySide6.QtCore import Qt,QUrl
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QDialog,QLabel,QLineEdit,QVBoxLayout,QPushButton,QHBoxLayout,QMessageBox
    dialog=QDialog(host)
    dialog.setWindowTitle('스크린닷 / 설치 및 데이터 위치')
    dialog.resize(720,480)
    layout=QVBoxLayout(dialog)
    layout.setContentsMargins(22,18,22,18)
    layout.setSpacing(10)
    instruction=QLabel(('업데이트할 때는 번역 결과를 저장한 뒤 앱을 닫고 새 설치 파일을 실행하세요. 기존 설치 위치가 먼저 선택됩니다.'
                       if INSTALLED else 'ZIP판에서 설치형으로 바꾸려면 새 앱의 PC 모델에서 이전 폴더 가져오기를 선택하세요.'))
    instruction.setWordWrap(True)
    layout.addWidget(instruction)
    def reveal(path):
        if not path.is_dir():
            QMessageBox.information(dialog,'폴더 확인','아직 파일을 저장하지 않았거나 폴더가 없습니다.')
        elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(dialog,'폴더 확인','탐색기에서 폴더를 열 수 없습니다.')
    for label,path in [('프로그램 / '+('설치형' if INSTALLED else '압축판 또는 소스'), APP),
                       ('PC 모델',MODELS),('API 키와 사용 기록',DATA),
                       ('PNG 저장 시 처음 열리는 폴더',save_folder(host.settings))]:
        line=QHBoxLayout()
        left=QVBoxLayout()
        title=QLabel(label)
        title.setObjectName('drawerTitle')
        # Paths can be long unbroken strings. Keep the full value selectable
        # and horizontally scrollable even on a small, high-DPI display.
        info=QLineEdit(str(path))
        info.setReadOnly(True)
        info.setAccessibleName(label)
        info.setCursorPosition(0)
        info.setToolTip(str(path))
        left.addWidget(title)
        left.addWidget(info)
        line.addLayout(left,1)
        button=QPushButton('폴더 열기')
        button.clicked.connect(lambda _,p=path:reveal(p))
        line.addWidget(button)
        layout.addLayout(line)
    tip=QLabel('사전과 설정은 현재 Windows 계정에 보관합니다. 실행 기록은 앱을 닫으면 사라집니다. 필요한 결과는 PNG로 저장하세요.')
    tip.setWordWrap(True)
    layout.addWidget(tip)
    close=QPushButton('닫기')
    close.clicked.connect(dialog.accept)
    layout.addWidget(close,0,Qt.AlignRight)
    dialog.exec()
    dialog.deleteLater()
