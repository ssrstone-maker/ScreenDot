"""Model manager. Opening the dialog never downloads or sends an image."""
from pathlib import Path
import shutil
from PySide6.QtCore import Qt, QThread, Signal, QLockFile
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QProgressBar, QFileDialog, QFrame)
import pc_specs
import model_store as store

INFO = {
    'ocr': ('문자 인식만 설치', 'API에 앞서 PC에서 원문 위치를 대조합니다. 번역 모델은 받지 않습니다.'),
    'context': ('정밀 번역 / NLLB 제외', 'Qwen으로 번역합니다. 정밀 모델로 처리하지 못한 문구는 경량 번역으로 보완할 수 없습니다.'),
    'light': ('경량 번역', '내장 그래픽에서도 사용할 수 있습니다. 원문 위치에 배경색을 맞춘 상자로 표시합니다.'),
    'precise': ('정밀 번역', '만화와 포스터의 글자 배치를 살려 번역합니다. 일본어 손글씨를 직접 읽을 수 있습니다.'),
    'restore': ('배경 복원', '번역문 뒤에 남는 원문을 줄이는 추가 기능입니다. PC 번역 모델과 함께 사용하세요.'),
    'hand': ('손글씨 대조', '전체 API에서 일본어 손글씨 누락을 대조하는 추가 기능입니다. PC 정밀의 손글씨 번역과 별개입니다.'),
}


def label(s='', style=''):
    v=QLabel(s)
    v.setTextFormat(Qt.PlainText)
    v.setWordWrap(True)
    v.setObjectName(style)
    return v


class Job(QThread):
    status=Signal(int,str)

    def __init__(self,mode,action,source,parent):
        super().__init__(parent)
        self.mode,self.action,self.source=mode,action,source
        self.success=False
        self.message='작업을 마치지 못했습니다.'

    def run(self):
        try:
            (store.ROOT/'install').mkdir(parents=True,exist_ok=True)
        except OSError:
            self.message='모델 저장 폴더를 만들 수 없습니다. 저장 위치와 쓰기 권한을 확인하세요.'
            return
        lock=QLockFile(str(store.ROOT/'install/.model-setup.lock'))
        lock.setStaleLockTime(0)
        if not lock.tryLock(0):
            self.message='다른 설치가 진행 중이거나 폴더에 쓰기 권한이 없습니다. 내 문서 등 쓰기 가능한 위치에서 실행하세요.'
            return
        try:
            task=store.Install(self.mode,self.status.emit,self.isInterruptionRequested)
            missing=task.run(self.action,self.source)
            self.success=not missing
            if missing:
                self.message=f'가져오기를 마쳤습니다. 남은 파일 {len(missing)}개는 설치를 눌러 받으세요.'
            else:
                self.message='파일 검증 완료. '+('이 기능은 필요할 때 자동으로 사용합니다.' if self.mode=='hand' else '바로 사용할 수 있습니다.')
        except store.Stopped:
            self.message='중지했습니다. 완료한 파일은 유지되며 중단된 파일부터 다시 받을 수 있습니다.'
        except PermissionError:
            self.message='쓰기 권한이 없습니다. 압축을 내 문서 등 쓰기 가능한 폴더에 풀어 다시 실행하세요.'
        except Exception as exc:
            self.message='설치 확인 필요  /  '+str(exc)[:200]
        finally:
            lock.unlock()


class Manager(QDialog):
    def __init__(self,host,mode):
        super().__init__(host)
        self.host=host
        self.job=None
        self.verified=set()
        self.setWindowTitle('스크린닷 / PC 모델 관리')
        self.setMinimumWidth(560)
        self.resize(600,520)
        layout=QVBoxLayout(self)
        layout.setContentsMargins(24,20,24,18)
        layout.setSpacing(10)
        layout.addWidget(label('PC 모델 간편 설치','brandName'))
        self.pc=pc_specs.machine()
        layout.addWidget(label(self.pc.summary().replace(' · ','  /  '),'muted'))
        self.pick=QComboBox()
        for key,(title,_) in INFO.items():
            if key in ('context','light','precise') and (key=='context')==host.nllbEnabled():continue
            self.pick.addItem(title,key)
        self.pick.setCurrentIndex(self.pick.findData(mode))
        layout.addWidget(self.pick)
        self.about=label()
        layout.addWidget(self.about)
        card=QFrame()
        card.setObjectName('modelCard')
        inner=QVBoxLayout(card)
        inner.setContentsMargins(15,12,15,12)
        self.count=label('','drawerTitle')
        self.space=label()
        self.path=label(str(store.ROOT),'muted')
        self.path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.tip=label('','muted')
        for item in (self.count,self.space,self.path,self.tip):
            inner.addWidget(item)
        layout.addWidget(card)
        self.terms=label('','muted')
        layout.addWidget(self.terms)
        self.licenseLink=QLabel('<a href="https://www.intel.com/content/www/us/en/developer/articles/license/end-user-license-agreement.html">Intel 이용 약관</a>　<a href="https://creativecommons.org/licenses/by-nc/4.0/deed.ko">NLLB 비영리 조건</a>')
        self.licenseLink.setOpenExternalLinks(True)
        layout.addWidget(self.licenseLink)
        self.message=label()
        self.message.setMinimumHeight(40)
        layout.addWidget(self.message)
        self.bar=QProgressBar()
        self.bar.setFixedHeight(7)
        self.bar.setTextVisible(False)
        self.bar.hide()
        layout.addWidget(self.bar)
        layout.addStretch()
        actions=QHBoxLayout()
        layout.addLayout(actions)
        def button(title,fn):
            b=QPushButton(title)
            b.setAutoDefault(False)
            b.clicked.connect(fn)
            actions.addWidget(b)
            return b
        self.copyBtn=button('이전 폴더에서 가져오기',self.importFiles)
        self.checkBtn=button('파일 검사',lambda:self.start('check'))
        actions.addStretch()
        self.closeBtn=button('닫기',self.reject)
        self.go=button('설치',self.activate)
        self.go.setObjectName('primary')
        self.pick.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        self.mode=m=self.pick.currentData()
        self.licenseLink.setVisible(m in ('light','precise'))
        missing,download,required=store.inventory(m)
        self.missing=bool(missing)
        drive=store.ROOT
        while not drive.exists() and drive!=drive.parent:drive=drive.parent
        try:free=shutil.disk_usage(drive).free
        except OSError:free=0
        needs_base=m in ('restore','hand') and bool(store.inventory('ocr')[0])
        kind={'context':'precise','ocr':'light','hand':'light'}.get(m,m)
        gpu=pc_specs.cuda_problem(self.pc) if kind=='precise' else ''
        profile=pc_specs.PROFILES[kind]
        self.about.setText(INFO[m][1])
        self.count.setText('설치 파일 있음' if not missing else f'설치할 파일 {len(missing)}개')
        self.space.setText(f'다운로드 약 {store.pretty(download)}    /    추가 공간 약 {store.pretty(required)}    /    남은 공간 {store.pretty(free)}')
        self.tip.setText(f'최소 CPU {profile.threads}스레드, RAM {profile.ram}GB'+
                         ('  /  NVIDIA 8GB 이상, CUDA 12.4 이상' if profile.cuda else '  /  내장 그래픽 가능'))
        self.terms.setText({
            'ocr':'RapidOCR, Manga OCR  /  비영리 번역 모델을 받지 않습니다.',
            'context':'문자 인식, Qwen3.5 9B, llama.cpp  /  NLLB와 Intel OpenMP 제외',
            'light':'RapidOCR, Manga OCR, NLLB-200  /  NLLB는 비상업용입니다 (CC BY-NC 4.0).',
            'precise':'경량 모델 포함, Qwen3.5 9B, llama.cpp  /  NLLB는 비상업용입니다 (CC BY-NC 4.0).',
            'hand':'일본 국립국회도서관 NDLOCR-Lite  /  CC BY 4.0',
            'restore':'LaMa ONNX  /  번역 모델과 별도로 설치됩니다.'
        }[m]+('\nCPU 실행에 필요한 Intel OpenMP는 Intel의 PyPI 배포본에서 받습니다. 설치 전 약관을 확인하세요.' if m in ('light','precise') and store.cpu.MANAGED else '')+
           '\n설치 중에는 이미지나 API 키를 보내지 않습니다.')
        self.checkBtn.setEnabled(not missing)
        self.copyBtn.setEnabled(bool(missing) and not needs_base and not gpu)
        self.go.setText('설치' if missing else ('검사하기' if m=='hand' else '이 방식 사용'))
        self.go.setVisible(m not in ('hand','ocr') or bool(missing))
        reason=gpu or ('먼저 문자 인식 또는 번역 모델을 설치하세요.' if needs_base else '')
        if missing and required>free:
            reason='저장 공간이 부족합니다. 공간을 확보한 뒤 다시 여세요.'
            self.copyBtn.setEnabled(False)
        if not missing and m not in ('hand','ocr') and (self.host.result is not None or self.host.apiDraft is not None):
            reason='현재 번역을 저장하고 닫은 뒤 번역 방식을 바꿀 수 있습니다.'
        self.go.setEnabled(not reason)
        if not self.host.nllbEnabled() and m=='restore' and not missing and self.host.provider.currentIndex()!=0:
            self.go.setVisible(False)
            reason='설치되었습니다. PC 정밀 또는 API 문자 번역에서 배경 복원을 선택하세요.'
        self.message.setText(reason or pc_specs.advice(kind,self.pc) or (
            '기존 파일을 확인하고 필요한 파일만 설치합니다.' if missing else '다시 받을 필요가 없습니다. 파일 검사로 손상 여부를 확인할 수 있습니다.'))

    def importFiles(self):
        path=QFileDialog.getExistingDirectory(self,'이전 스크린닷 폴더 또는 그 안의 app 폴더 선택')
        if not path:return
        source=Path(path)
        if (source/'app/models').is_dir():source=source/'app'
        self.start('import',source)

    def activate(self):
        if self.job:
            self.cancelled=True
            self.job.requestInterruption()
            self.go.setEnabled(False)
            self.message.setText('진행 중인 파일 정리 중…')
        elif self.missing:
            self.start('install')
        elif self.mode not in self.verified:
            self.start('use')
        else:
            self.accept()

    def start(self,action,source=None):
        if self.job:return
        self.action=action
        self.cancelled=False
        self.verified.discard(self.mode)
        self.job=Job(self.mode,'check' if action=='use' else action,source,self)
        for item in (self.pick,self.copyBtn,self.checkBtn,self.closeBtn):item.setEnabled(False)
        self.go.show()
        self.go.setEnabled(True)
        self.go.setText('중지')
        self.bar.setValue(0)
        self.bar.show()
        self.job.status.connect(self.progress)
        self.job.finished.connect(self.finishedJob)
        self.job.start()

    def progress(self,percent,text):
        self.bar.setValue(percent)
        self.message.setText(text)

    def finishedJob(self):
        job,self.job=self.job,None
        job.deleteLater()
        self.bar.hide()
        self.pick.setEnabled(True)
        self.closeBtn.setEnabled(True)
        self.refresh()
        if self.go.isEnabled() or not job.success or self.mode in ('hand','ocr'):
            self.message.setText(job.message)
        if job.success and not self.cancelled:
            self.verified.add(self.mode)
            if self.action=='use' and self.go.isEnabled():self.accept()
        elif not self.cancelled and not self.missing and self.mode!='hand':
            self.go.setEnabled(False)

    def closeEvent(self,event):
        if self.job:
            self.reject()
            event.ignore()
            return
        super().closeEvent(event)

    def reject(self):
        if self.job:
            self.activate()
            return
        super().reject()


def open_manager(host,mode):
    if host.busy or host.loop or getattr(host,'modelDialog',None):return
    dialog=host.modelDialog=Manager(host,mode)
    try:
        if dialog.exec()!=QDialog.Accepted:return
        # Selecting a local preset must never trigger a paid callback, discard
        # a review draft, or rerun an image without the user's knowledge.
        host.usePC(dialog.mode)
    finally:
        host.modelDialog=None
        dialog.deleteLater()
        host.ui.refreshModels()
