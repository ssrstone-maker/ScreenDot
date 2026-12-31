"""ScreenDot desktop tools. Recordings, frames and history never go into QSettings."""
from PySide6.QtWidgets import (QApplication,QLabel,QDialog,QVBoxLayout,QHBoxLayout,QPushButton,
    QCheckBox,QPlainTextEdit,QDoubleSpinBox,QFormLayout,QListWidget,QMenu,QMessageBox,QToolTip,QSpinBox)
from PySide6.QtCore import Qt,QTimer,QRect,QPoint,QThread,Signal
from PySide6.QtGui import QPixmap,QCursor
import ctypes as C
import json,time,unicodedata
from collections import OrderedDict
from PIL import ImageChops

def button(text,fn,main=False):
    w=QPushButton(text)
    if main:w.setObjectName('primary')
    w.clicked.connect(lambda:fn())
    return w

def line(*widgets):
    r=QHBoxLayout()
    for w in widgets:
        if w is None:r.addStretch()
        else:r.addWidget(w)
    return r

def title(text):
    w=QLabel(text);w.setObjectName('logo');return w

def dollars(value):
    return f'US$ {value:.5f}'

class CheckLine(QThread):
    checked=Signal(str)
    def run(self):
        import scan
        try:self.checked.emit(scan.reread(self.pic,self.row,self.progress))
        except Exception:self.checked.emit('')
    def progress(self,s):pass

class Tools:
    def initTools(self):
        import local_engine
        self.gallery=[]
        self.memo=OrderedDict()
        self.lastArea=None;self.loop=False;self.again=False;self.prior=None
        self.pendingRead=None;self.inspector=None;self.staged=None
        self.ledger=json.loads(self.settings.value('usage14','{}'))
        self.terms=json.loads(self.settings.value('dictionary14','{}'))
        import api_meter
        self.prices={**api_meter.DEFAULT,**json.loads(self.settings.value('prices14','{}'))}
        self.seconds=int(self.settings.value('interval14',3))
        self.remember=self.settings.value('history14','0')=='1'
        local_engine.set_warm(self.settings.value('warm14','0')=='1')
        self.repeatBtn=button('같은 영역',self.recapture)
        self.autoBtn=button('자동 번역',self.toggleLoop)
        self.side=QPushButton('좌우 비교');self.side.setCheckable(True)
        self.side.setToolTip('왼쪽 원본에 주황색은 하단으로 옮긴 문구, 분홍색은 확인이 필요한 문구를 표시합니다.')
        self.side.toggled.connect(lambda _:self.display())
        self.archiveBtn=button('기록',self.history)
        self.prefBtn=button('사전 · 설정',self.configure)
        self.costBtn=button('API 사용량',self.costs)
        self.reviewBtn=button('다시 읽기',self.inspectRows)
        self.reviewBtn.setToolTip('문구를 골라 OCR을 재시도하거나 원문을 바로잡습니다.')
        self.preview.setMouseTracking(True)
        self.preview.mouseMoveEvent=self.overText
        self.preview.setContextMenuPolicy(Qt.CustomContextMenu)
        self.preview.customContextMenuRequested.connect(self.menuAt)
        self.tick=QTimer(self);self.tick.setSingleShot(True);self.tick.timeout.connect(self.recapture)
        self.hotkeys={}
        for i,ch,fn,btn in [(5922,'D',self.recapture,self.repeatBtn),(5923,'R',self.toggleLoop,self.autoBtn)]:
            if C.windll.user32.RegisterHotKey(None,i,0x4003,ord(ch)):
                self.hotkeys[i]=fn;btn.setToolTip('Ctrl + Alt + '+ch)
            else:btn.setToolTip('전역 단축키 사용 중 · 버튼으로 실행')
        self.autoBtn.setToolTip(self.autoBtn.toolTip()+' · 내 PC 전용 · 다시 눌러 중지')

    def toolsEnabled(self,busy):
        self.repeatBtn.setEnabled(not busy and self.lastArea is not None and not self.loop)
        self.autoBtn.setEnabled(self.loop or (not busy and self.lastArea is not None and not self.usesApi()))
        self.reviewBtn.setEnabled(not busy and bool(self.cache.get(self.sourceKey())))
        for btn in (self.archiveBtn,self.prefBtn,self.costBtn,self.side):btn.setEnabled(not busy)
        if self.loop:
            for w in (self.provider,self.lang,self.hand,self.conf,self.archiveBtn,self.prefBtn,self.costBtn,self.clear,
                      self.phraseBtn,self.reviewBtn,self.openBtn,self.pasteBtn,self.typeBtn,self.cap,self.translate,self.logoBox,self.styleBox,self.inplace,self.save):w.setEnabled(False)

        self.ui.update()

    def toggleLoop(self):
        if self.loop:return self.pause()
        if self.selecting or self.again or not self.lastArea or self.busy or self.usesApi() or QApplication.activeModalWidget():return
        self.loop=True;self.autoBtn.setText('자동 중지');self.inplace.setEnabled(False)
        self.note.setText('자동 번역 중 · 같은 영역을 반복해서 읽습니다. 중지하려면 자동 중지 또는 Esc')
        self.toolsEnabled(False);self.recapture()

    def pause(self):
        self.tick.stop()
        if self.loop and self.worker:self.worker.requestInterruption()
        if self.loop:
            self.loop=False;self.autoBtn.setText('자동 번역')
            self.controls(self.busy)
            self.note.setText('자동 번역을 중지했습니다.')
        self.again=False
        if self.popup:self.unfloat(True)
        if self.isHidden() or self.isMinimized():self.restore()

    def recapture(self):
        if self.selecting or self.busy or not self.lastArea or self.again or QApplication.activeModalWidget():return
        if self.loop and self.usesApi():return self.pause()
        if self.popup:self.unfloat(False)
        QToolTip.hideText();self.again=True
        if not self.loop or self.frameGeometry().intersects(self.lastArea):self.hide()
        QTimer.singleShot(200,self.captureAgain)

    def captureAgain(self):
        from lens import photo
        if not self.again:return
        self.again=False
        r=self.lastArea
        screen=QApplication.screenAt(r.center())
        if not screen or not screen.geometry().contains(r):
            self.pause();self.note.setText('모니터 구성이 바뀌었습니다. 영역을 다시 지정하세요.');return
        pos=r.topLeft()-screen.geometry().topLeft()
        grab=screen.grabWindow(0,pos.x(),pos.y(),r.width(),r.height())
        if grab.isNull():
            self.pause();self.note.setText('지정한 영역을 캡처하지 못했습니다.');return
        img=photo(grab.toImage())
        if not self.loop:self.restore()
        elif not self.inplace.isChecked() and self.isHidden():self.showNormal()
        from lens import enabled_rows
        retry=(not self.loop and self.provider.currentIndex()!=1 and self.applied and
               any(hasattr(self.displayTr[i],'drafts') for i in enabled_rows(self.displayRows,*self.applied)))
        if not retry and self.box==r and self.sourceKey()==self.rowKey and self.pic and self.pic.size==img.size and self.result and not ImageChops.difference(img,self.pic).getbbox():
            self.note.setText('화면 변화 없음 · 마지막 번역 유지')
            self.showCapture()
            return
        self.acceptPic(img,r)

    def showCapture(self):
        from lens import Float
        if self.box and self.inplace.isChecked():
            if self.popup:self.unfloat(False)
            self.popup=Float(self,self.box,self.result);self.showMinimized()
            QTimer.singleShot(80,self.present)
        if self.loop:self.tick.start(self.seconds*1000)

    def record(self):
        if not self.remember or not self.result:return
        item=(time.strftime('%H시 %M분 %S초'),self.pic,self.result,self.rowKey,self.cacheKey,
              self.displayRows,list(self.displayTr),self.applied,self.caption.text(),not self.caption.isHidden(),self.displayStyle,self.displayFont,self.unplaced,self.checkNeeded)
        if self.gallery and self.gallery[0][1] is self.pic:self.gallery.pop(0)
        self.gallery.insert(0,item)
        while len(self.gallery)>8 or (len(self.gallery)>1 and sum(e[1].width*e[1].height for e in self.gallery)>16000000):self.gallery.pop()

    def history(self):
        d=QDialog(self);d.setWindowTitle('스크린닷 · 이번 실행의 기록')
        p=QVBoxLayout(d);p.addWidget(title('최근 번역'))
        box=QListWidget();p.addWidget(box)
        for stamp,im,*_ in self.gallery:box.addItem(f'{stamp}     {im.width} × {im.height} px')
        preview=QLabel('설정에서 기록을 켜면 이후 결과가 남습니다.' if not self.remember else '아직 저장된 기록이 없습니다.')
        preview.setAlignment(Qt.AlignCenter);preview.setFixedSize(460,275);p.addWidget(preview)
        def show(i):
            if i>=0:preview.setPixmap(self.gallery[i][2].scaled(preview.size(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
        box.currentRowChanged.connect(show);box.setCurrentRow(0)
        def clear():
            self.gallery.clear();self.memo.clear();d.reject()
        p.addLayout(line(button('기록 비우기',clear),None,button('닫기',d.reject),button('불러오기',d.accept,True)))
        if not d.exec() or box.currentRow()<0:return
        from lens import pix
        stamp,pic,result,rk,ck,rows,tr,applied,caption,vis,self.displayStyle,self.displayFont,self.unplaced,self.checkNeeded=self.gallery[box.currentRow()]
        self.styleBox.blockSignals(True);self.styleBox.setCurrentIndex(self.displayStyle);self.styleBox.blockSignals(False)
        self.lang.setCurrentText(rk.split('·')[0]);self.hand.setChecked('·손글씨' in rk)
        self.provider.setCurrentIndex(ck[1] if isinstance(ck[1],int) else 1)
        self.apiDraft=None
        self.displayRows=rows;self.displayTr=list(tr);self.pic=pic;self.original=pix(pic);self.result=result;self.applied=applied
        self.box=self.enlarged=None;self.rowKey=rk;self.cacheKey=ck
        self.cache={rk:rows,ck:tr};self.excluded={rk:set(applied[1])}
        self.logoBox.blockSignals(True);self.logoBox.setCurrentIndex(applied[0]);self.logoBox.blockSignals(False)
        self.zoom=0;self.fit.setText('100%');self.caption.setToolTip("");self.caption.setText(caption);self.caption.setVisible(vis)
        self.controls(False);self.display();self.note.setText('최근 번역을 불러왔습니다.')

    def configure(self):
        import local_engine
        d=QDialog(self);d.setWindowTitle('스크린닷 · 사전과 설정');d.resize(540,480)
        v=QVBoxLayout(d);v.addWidget(title('사용자 사전'))
        v.addWidget(QLabel('한 줄에 원문 = 번역을 입력하세요. 일치하는 문구를 우선 적용합니다.'))
        edit=QPlainTextEdit();edit.setPlaceholderText('원문 = 한국어 표기');edit.setPlainText('\n'.join(k+' = '+s for k,s in self.terms.items()));v.addWidget(edit)
        v.addWidget(QLabel('API 사용 시 문구에 해당하는 용어만 전송 전 확인합니다.'))
        warm=QCheckBox('정밀 모델을 첫 사용 후 메모리에 유지');warm.setChecked(local_engine.keep_warm);v.addWidget(warm)
        history=QCheckBox('실행 중 최근 결과 기록 · 최대 8장 · 종료하면 삭제');history.setChecked(self.remember);v.addWidget(history)
        interval=QSpinBox();interval.setRange(1,120);interval.setValue(self.seconds);interval.setSuffix(' 초')
        v.addLayout(line(QLabel('자동 번역 완료 후 대기'),interval,None))
        error=QLabel();v.addWidget(error)
        def save():
            terms={}
            for i,s in enumerate(edit.toPlainText().splitlines(),1):
                if not s.strip():continue
                a,_,b=s.partition('=')
                if not a.strip() or not b.strip() or len(s)>160:return error.setText(f'{i}번째 줄의 형식과 길이를 확인하세요.')
                terms[unicodedata.normalize('NFKC',a.strip())]=b.strip()
            changed=terms!=self.terms
            self.terms=terms;self.seconds=interval.value();self.remember=history.isChecked()
            if not self.remember:self.gallery.clear();self.memo.clear()
            local_engine.set_warm(warm.isChecked())
            for k,val in [('warm14',int(warm.isChecked())),('interval14',self.seconds),('history14',int(self.remember)),('dictionary14',json.dumps(terms))]:
                self.settings.setValue(k,str(val))
            if changed:
                self.cache={k:r for k,r in self.cache.items() if isinstance(k,str)}
                self.memo.clear();self.gallery.clear();self.invalidate()
            d.accept()
        v.addLayout(line(None,button('취소',d.reject),button('저장',save,True)));d.exec()

    def account(self,model,usage):
        if usage is None:return
        rec=self.ledger.setdefault(model,[0,0,0,0,0])
        for i,v in enumerate((1,int(usage),getattr(usage,'input',0),getattr(usage,'output',0),getattr(usage,'cached',0))):rec[i]+=v
        self.settings.setValue('usage14',json.dumps(self.ledger))

    def costs(self):
        import api_meter,sqlite3
        d=QDialog(self);d.setWindowTitle('API 사용량과 비용');p=QVBoxLayout(d)
        p.addWidget(title('요청별 사용 기록 · 최신순'))
        history=QPlainTextEdit();history.setReadOnly(True);history.setMinimumSize(620,180)
        try:
            records=api_meter.records()
            items=[]
            for k in ('합성','번역','전체 번역·합성'):
                group=[r for r in records if r['kind']==k]
                costs=[r['cost'] for r in group if r['cost'] is not None]
                subtotal=api_meter.money(sum(costs)) if costs else '—'
                items.append(f"{k} {len(group)}건 · 비용 추정 가능 {len(costs)}건 {subtotal} · 미확인 {len(group)-len(costs)}건")
            p.addWidget(QLabel('\n'.join(items)))
            history.setPlainText('\n\n'.join(
                f"{r['time']}  {r['kind']}  {r['model']}  {r['size']} {r['quality']}  {r['status']}\n"
                +(f"추론 강도 {r['effort']}" + (f"  /  출력 중 추론 {r['reasoning_tokens']:,} 토큰" if 'reasoning_tokens' in r else '')+'\n' if 'effort' in r else '')
                +'예상  '+api_meter.describe(r['expected'],r['estimate'])+'\n'
                +'응답  '+api_meter.describe(r['used'],r['cost']) for r in records) or '아직 API 요청 기록이 없습니다.')
        except (OSError,sqlite3.Error,ValueError):history.setPlainText('사용 기록을 읽을 수 없습니다.')
        p.addWidget(history)
        p.addWidget(QLabel('응답은 API 처리 상태입니다. 금액은 요청 당시 단가로 계산한 추정치입니다.\n기기 내 보관 · 키, 이미지, 문장은 저장하지 않습니다.'))
        p.addWidget(title('번역 누적 사용량 및 단가 · 이전 버전 포함'))
        from PySide6.QtWidgets import QComboBox
        models=QComboBox();models.addItems(list(dict.fromkeys([self.model,*self.ledger,*self.prices])));p.addWidget(models)
        info=QLabel();p.addWidget(info)
        form=QFormLayout();p.addLayout(form)
        fields=[]
        for label in ['입력 단가','출력 단가','캐시 입력 단가','누적 알림 기준']:
            w=QDoubleSpinBox();w.setRange(0,100000);w.setDecimals(5);w.setPrefix('US$ ');fields.append(w);form.addRow(label,w)
        p.addWidget(QLabel('번역 모델의 100만 토큰당 단가입니다. 미등록 모델은 단가를 입력하세요.\nAPI 합성은 확인 창에 표시된 비전 모델의 단가를 사용합니다.'))
        def refresh():
            model=models.currentText();n,total,ii,oo,cc=self.ledger.get(model,[0]*5)
            a,b,c,cap=self.prices.get(model,[0]*4)
            cost=((ii-cc)*a+oo*b+cc*(c or a))/1e6
            estimate=dollars(cost) if a and b and ii+oo==total else '단가 또는 상세 사용량 필요'
            info.setText(f'{n}건 · {total:,} 토큰  /  입력 {ii:,} · 출력 {oo:,}\n추정 비용  {estimate}')
            for w,num in zip(fields,(a,b,c,cap)):w.setValue(num)
        def save():
            self.prices[models.currentText()]=[w.value() for w in fields]
            self.settings.setValue('prices14',json.dumps(self.prices));refresh()
        models.currentIndexChanged.connect(refresh);refresh()
        p.addLayout(line(None,button('단가 적용',save,True),button('닫기',d.accept)));d.exec()

    def budget(self):
        n,total,ii,oo,cc=self.ledger.get(self.model,[0]*5)
        a,b,c,cap=self.prices.get(self.model,[0]*4)
        cost=((ii-cc)*a+oo*b+cc*(c or a))/1e6
        if not a or not b or ii+oo!=total:return f'누적 {total:,} 토큰 · 비용 추정 미설정\n'
        return ('누적 알림 기준에 도달했습니다.\n' if cap and cost>=cap else '')+f'누적 추정 {dollars(cost)} · {total:,} 토큰\n'

    def at(self,pos):
        rows=self.cache.get(self.sourceKey())
        if not self.pic or not rows or self.busy or self.loop:return None
        pm=self.preview.pixmap()
        if not pm or pm.isNull():return None
        width=pm.width()//(2 if getattr(self,'showingSide',False) else 1)
        if not width:return None
        x=(pos.x()%width)*self.pic.width/width;y=pos.y()*self.pic.height/pm.height()
        for i,((l,t,r,b),_,_) in enumerate(rows):
            if l<=x<r and t<=y<b:return i
        return None

    def overText(self,event):
        from html import escape
        i=self.at(event.position().toPoint())
        if i is None:
            if QToolTip.isVisible():QToolTip.hideText()
            return
        t=self.cache[self.sourceKey()][i][1]
        QToolTip.showText(event.globalPosition().toPoint(),f'<b>{i+1} · 원문</b>　{escape(t)}<br>우클릭으로 다시 읽기',self.preview)

    def menuAt(self,pos):
        i=self.at(pos)
        if i is not None:self.inspectRows(i)

    def inspectRows(self,i=0):
        if self.busy or self.loop:return
        rk=self.sourceKey()
        rows=self.cache.get(rk)
        if not rows:return
        d=QDialog(self);d.setWindowTitle('스크린닷 · 문구 다시 읽기');d.resize(620,510)
        v=QVBoxLayout(d)
        preview=QLabel();preview.setAlignment(Qt.AlignCenter);preview.setFixedHeight(115);v.addWidget(preview)
        box=QListWidget();v.addWidget(box)
        provider=self.provider.currentIndex()
        tr=self.cache.get((rk,self.model if provider==1 else provider)) or ['']*len(rows)
        for n,(_,t,_) in enumerate(rows):
            mark=''
            if n in self.excluded.get(rk,set()) or (getattr(rows[n][0],'caption',False) and self.logoBox.currentIndex()==2):mark='제외'
            elif self.result:
                if hasattr(tr[n],'drafts'):mark='미번역'
                elif n in self.unplaced:mark='하단'
                elif n in self.checkNeeded:mark='확인 필요'
            draft=' / '.join(getattr(tr[n],'drafts',()))
            shown=tr[n] or ('검증 실패 후보  '+draft if draft else '—')
            source=f'{t.initial}  →  재인식 {t}' if hasattr(t,'initial') else t
            box.addItem(f'{n+1}  {mark}   {source}   →   {shown}')
        edit=QPlainTextEdit();edit.setFixedHeight(62);v.addWidget(edit)
        info=QLabel('원문을 고치거나 이미지에서 다시 읽은 뒤 적용하세요.');v.addWidget(info)
        def update(n):
            if n<0:return
            b,t,_=rows[n];edit.setPlainText(t)
            preview.setPixmap(self.original.copy(QRect(b[0],b[1],b[2]-b[0],b[3]-b[1])).scaled(550,112,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        box.currentRowChanged.connect(update);box.setCurrentRow(i)
        def check():
            from PySide6.QtCore import QEventLoop
            wait=QEventLoop()
            w=CheckLine();w.pic=self.pic;w.row=rows[box.currentRow()]
            got=[]
            w.checked.connect(got.append);w.finished.connect(wait.quit)
            d.setEnabled(False);info.setText('내 PC에서 다시 읽는 중…')
            w.start();wait.exec();w.wait();d.setEnabled(True)
            if got and got[0]:
                edit.setPlainText(got[0]);info.setText('후보를 확인하고 적용하세요.')
            else:info.setText('다시 읽지 못했습니다. 직접 수정할 수 있습니다.')
        def apply():
            n=box.currentRow()
            if not edit.toPlainText().strip():return info.setText('원문이 비어 있습니다.')
            if getattr(rows[n][0],'caption',False) and self.logoBox.currentIndex()==2:return info.setText('로고 번역 설정을 먼저 변경하세요.')
            d.accept()
        v.addLayout(line(button('인식 재시도',check),None,button('취소',d.reject),button('이 문구 다시 번역',apply,True)))
        if not d.exec():return
        n=box.currentRow()
        t=edit.toPlainText().strip()
        self.staged=self.cache,self.rowKey,self.cacheKey
        self.cache=self.cache.copy()
        if t!=rows[n][1]:
            self.cache[rk]=list(rows);self.cache[rk][n]=(rows[n][0],t,rows[n][2])
            for key,values in list(self.cache.items()):
                if isinstance(key,tuple) and key[0]==rk:
                    self.cache[key]=list(values);self.cache[key][n]=None
        self.excluded.setdefault(rk,set()).discard(n)
        self.forced={n};self.begin()


