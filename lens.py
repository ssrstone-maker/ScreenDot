import re,sys,os,ctypes as C,ctypes.wintypes as W,traceback
import pc_specs
from pathlib import Path
from PySide6.QtCore import Qt,QRect,QPoint,Signal,QThread,QTimer,QAbstractNativeEventFilter,QSettings
from PySide6.QtGui import QFontDatabase,QPixmap,QImage,QPainter,QColor,QPen,QFont,QKeySequence,QShortcut,QCursor,QIcon
from PySide6.QtWidgets import (QApplication,QWidget,QLabel,QPushButton,QComboBox,QVBoxLayout,QHBoxLayout,QFileDialog,QMessageBox,QDialog,QLineEdit,QCheckBox,QProgressBar,QScrollArea,QFrame)
from PIL import Image,ImageOps
from vault import protect
BASE=Path(__file__).resolve().parent
VERSION='0.2.24'
TITLE=f'스크린닷 {VERSION} 개발판 / 화면 번역기'
API_COMPOSE,API_WHOLE=4,5
import screen_paths
HOME=screen_paths.DATA
KEY=HOME/'key.dpapi'
Image.MAX_IMAGE_PIXELS=48000000
def pix(im):
    return QPixmap.fromImage(QImage(im.tobytes(),im.width,im.height,im.width*3,QImage.Format_RGB888).copy())
def photo(q):
    q=q.convertToFormat(QImage.Format_RGBA8888)
    im=Image.frombytes('RGBA',(q.width(),q.height()),bytes(q.bits()))
    base=Image.new("RGB",im.size,"white");base.paste(im,mask=im.getchannel('A'));return base
def button(name,action,style=''):
    b=QPushButton(name);b.setObjectName(style);b.clicked.connect(lambda:action());b.setCursor(Qt.PointingHandCursor);return b
def row(*items):
    h=QHBoxLayout();h.setSpacing(8)
    for i in items:
        if i is None:h.addStretch()
        else:h.addWidget(i)
    return h
def combo(items):
    b=QComboBox();b.addItems(items);return b
def label(t,name=''):
    w=QLabel(t);w.setObjectName(name);return w
class KeyFilter(QAbstractNativeEventFilter):
    def __init__(self,host):
        super().__init__();self.host=host
    def nativeEventFilter(self,typ,msg):
        if bytes(typ) in (b'windows_generic_MSG',b'windows_dispatcher_MSG'):
            m=W.MSG.from_address(int(msg))
            if m.message==0x312 and m.wParam in self.host.hotkeys:
                QTimer.singleShot(0,self.host.hotkeys[m.wParam]);return True,0
            if m.message==0x312 and m.wParam==5921:
                QTimer.singleShot(0,self.host.snip);return True,0
        return False,0

class Select(QWidget):
    def __init__(self,host,screen):
        super().__init__(None,Qt.FramelessWindowHint|Qt.WindowStaysOnTopHint|Qt.Tool)
        self.host=host;self.screenObj=screen;self.start=None;self.rectsel=QRect()
        self.shot=screen.grabWindow(0)
        self.setScreen(screen);self.setGeometry(screen.geometry());self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)
    def paintEvent(self,e):
        p=QPainter(self);p.drawPixmap(self.rect(),self.shot)
        p.fillRect(self.rect(),QColor(9,19,33,105))
        if self.start is not None:
            p.setClipRect(self.rectsel);p.drawPixmap(self.rect(),self.shot);p.setClipping(False)
            p.setPen(QPen(QColor('#52f7d1'),2));p.drawRect(self.rectsel.adjusted(1,1,-1,-1))
        else:
            r=QRect((self.width()-366)//2,34,366,46)
            p.setBrush(QColor('#102d33'));p.setPen(Qt.NoPen);p.drawRoundedRect(r,12,12)
            p.setPen(Qt.white);p.drawText(r,Qt.AlignCenter,'번역할 곳을 드래그하세요     ·     Esc  취소')
        p.end()
    def mousePressEvent(self,e):
        if e.button()!=Qt.LeftButton:return self.host.abort()
        self.start=e.position().toPoint();self.update()
    def mouseMoveEvent(self,e):
        if self.start is not None:
            self.rectsel=QRect(self.start,e.position().toPoint()).normalized().intersected(self.rect());self.update()
    def mouseReleaseEvent(self,e):
        if self.start is None:return
        self.mouseMoveEvent(e);r=self.rectsel
        if min(r.width(),r.height())<8:return self.host.abort()
        sx=self.shot.width()/self.width();sy=self.shot.height()/self.height()
        area=QRect(round(r.x()*sx),round(r.y()*sy),round(r.width()*sx),round(r.height()*sy))
        q=self.shot.toImage().copy(area)
        self.host.taken(photo(q),QRect(self.mapToGlobal(r.topLeft()),r.size()))
    def keyPressEvent(self,e):
        if e.key()==Qt.Key_Escape:self.host.abort()

class Float(QWidget):
    def __init__(self,host,area,image):
        super().__init__(None,Qt.Tool|Qt.FramelessWindowHint|Qt.WindowStaysOnTopHint)
        self.host=host;self.image=image;self.before=False
        self.setScreen(QApplication.screenAt(area.center()));self.setGeometry(area)
        if host.loop:self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setCursor(Qt.PointingHandCursor)
    def paintEvent(self,e):
        p=QPainter(self);p.drawPixmap(self.rect(),self.host.original if self.before else self.image)
        p.setPen(QPen(QColor('#12bb9c'),2));p.drawRect(self.rect().adjusted(1,1,-1,-1))
        if not self.before and self.host.applied:
            active=enabled_rows(self.host.displayRows,*self.host.applied)
            todo=[i for i in active if hasattr(self.host.displayTr[i],'drafts')]
            if todo:
                p.setPen(QPen(QColor('#e44366'),2,Qt.DashLine))
                sx=self.width()/self.image.width();sy=self.height()/self.image.height()
                for i in todo:
                    x,y,r,b=self.host.displayRows[i][0]
                    p.drawRect(QRect(round(x*sx),round(y*sy),round((r-x)*sx),round((b-y)*sy)))
                banner=QRect(1,1,min(self.width()-2,172),24)
                p.fillRect(banner,QColor('#932741'));p.setPen(QColor('white'))
                p.drawText(banner,Qt.AlignCenter,f'미번역 {len(todo)}줄 · 우클릭으로 확인')
        p.end()
    def mousePressEvent(self,e):
        if e.button()==Qt.RightButton:self.host.pause()
        else:self.before=True;self.update()
    def mouseReleaseEvent(self,e):self.before=False;self.update()
    def keyPressEvent(self,e):
        if e.key()==Qt.Key_Escape:self.host.cancel()
        elif e.key()==Qt.Key_Space:self.before=True;self.update()
        elif e.key()==Qt.Key_Return:self.host.pause()
    def keyReleaseEvent(self,e):
        if e.key()==Qt.Key_Space:self.before=False;self.update()

def enabled_rows(rows,mode,excluded):
    return [i for i,(box,_,_) in enumerate(rows)
            if i not in excluded and not (mode==2 and getattr(box,'caption',False))]

def missing_rows(rows,tr,mode,excluded):
    return [i for i in enabled_rows(rows,mode,excluded) if not tr or tr[i] is None]

def visible_text(rows,tr,mode,excluded):
    use=set(enabled_rows(rows,mode,excluded))
    return [(text or '') if i in use else '' for i,text in enumerate(tr)]


def memo_scope(rows,ck):
    # A local contextual translation is valid for this reading sequence.
    # Reusing isolated hits from a previous capture can remove a heading,
    # one of a pair of labels, or the second line of a wrapped name.
    # External requests retain their existing per-line billing boundary.
    if not isinstance(ck,tuple) or ck[-1:]!=(0,):return ck
    return ck,tuple((lang,type(box).__name__,s) for box,s,lang in rows)

def prepared(rows,tr,mode,excluded,terms,memo,ck,forced):
    import quality,completion,row_delivery
    values=list(tr) if tr and len(tr)==len(rows) else [None]*len(rows)
    scope=memo_scope(rows,ck)
    borrowed=[]
    active=enabled_rows(rows,mode,excluded)
    for i in active:
        if i in forced or row_delivery.unresolved(rows[i],values[i]):values[i]=None
        if values[i] is None:
            values[i]=quality.direct(rows[i][1],terms)
            if values[i] is None and i not in forced:
                cached=memo.get((scope,quality.cachetag(rows,i)))
                if completion.acceptable(rows[i][1],cached,rows[i][2]):
                    values[i]=cached
                    borrowed.append(i)
    if scope!=ck and borrowed and any(values[i] is None for i in active):
        for i in borrowed:values[i]=None
    return values

class Work(QThread):
    note=Signal(str)
    done=Signal(object)
    fail=Signal(str)
    def __init__(self,job):
        super().__init__();self.job=job;self.response=None
    def run(self):
        try:
            import vision,quality,completion,row_delivery
            nllb_token=vision.allow_nllb.set(getattr(self,'nllb',True))
            ocr_token=vision._ocr_memo.set({})
            drafts={}
            draft_token=quality.drafts.set(drafts)
            pic,lang,rows,tr,styled,provider,key,model,family,hand,mode,excluded,terms,memo,ck,forced,prior=self.job
            import local_engine
            explicit = provider == 0 or hand
            model_token = local_engine.allow_model.set(explicit or not pc_specs.advice('precise', pc_specs.machine()))
            if explicit and local_engine.available() and not local_engine.loaded():
                problem=pc_specs.load_problem(hand)
                if problem:raise ValueError(problem+' 또는 내 PC · 경량을 선택하세요.')
            api=provider==1
            import coverage_log
            self.trace,trace_token=coverage_log.start(pic)
            self.job=None
            def progress(s):
                if self.isInterruptionRequested():raise ValueError('취소했습니다.')
                self.note.emit(s)
            progress.precise=provider!=2
            fresh=not rows and not prior
            anchored=False
            usage=None
            import poster_map
            if not rows and not prior and provider==0 and styled in (1,API_COMPOSE) and mode==0 and lang=='일본어' and not hand:
                import local_finish
                anchored=local_finish.dialogue_page(pic)
                if anchored:progress.precise=False
                try:rows=[] if anchored else poster_map.read(pic,progress)
                except (RuntimeError,OSError) as exc:
                    coverage_log.event('poster_retry',reason=type(exc).__name__)
                    rows=None
            if not rows:
                views=[]
                if hand:
                    import hand_page
                    rows=hand_page.recognize_with_recovery(pic,lang,progress)
                else:
                    if prior:
                        import scan
                        rows=scan.repeat(pic,prior,lang,progress)
                    if not rows:
                        import read_votes
                        token=read_votes.start()
                        try:
                            try:rows=vision.ocr(pic,lang,progress)
                            finally:views=read_votes.end(token)
                        except ValueError as exc:
                            if lang!='일본어' or mode!=0 or not str(exc).startswith('글자를 찾지'):raise
                            rows=read_votes.blank(pic,views,progress)
                            if not rows and progress.precise:
                                import poster_recovery
                                rows=poster_recovery.blank(pic,views,progress)
                            if not rows and provider==0:
                                import coverage_rescue
                                rows=coverage_rescue.reconcile(pic,[],[],views,progress,terms,self.trace)
                            if not rows:raise
                coverage_log.rows('page',rows)
                import source_guard,print_overlap
                try:rows=print_overlap.unique_rows(source_guard.selected(rows,lang))
                except ValueError:
                    if (not views and provider!=0) or mode!=0 or lang!='일본어':raise
                    rows=read_votes.blank(pic,views,progress)
                    if not rows and progress.precise:
                        import poster_recovery
                        rows=poster_recovery.blank(pic,views,progress)
                    if not rows and provider==0:
                        import coverage_rescue
                        rows=coverage_rescue.reconcile(pic,[],[],views,progress,terms,self.trace)
                    if not rows:raise
                if views and lang in ('일본어','자동'):
                    rows=read_votes.apply(rows,views)
                    if lang=='일본어' and mode==0:
                        extra=read_votes.supplemental(pic,rows,views)
                        if extra!=rows:rows=vision._reading_order(extra)
                if progress.precise and mode==0 and lang in ('일본어','자동') and not hand:
                    import layout_audit
                    positioned=[]
                    rows=layout_audit.review(pic,rows,views,progress,positioned)
                    coverage_log.rows('layout',[(b,s,'일본어') for b,s in positioned])
                    coverage_log.rows('review',rows)
                    import line_groups
                    rows=line_groups.recover(pic,rows,progress)
                    import poster_recovery
                    rows=poster_recovery.refine(pic,rows,positioned,views,progress)
                    if provider==0:
                        import block_read
                        rows=block_read.refine(pic,rows,positioned,views,progress)
                        import offer_pairs
                        rows=offer_pairs.refine(pic,rows,positioned,views,terms)
                        coverage_log.rows('selected',rows)
                        import coverage_rescue
                        rows=coverage_rescue.reconcile(pic,rows,positioned,views,progress,terms,self.trace)
                        import form_text
                        rows=form_text.reconcile(rows,self.trace['candidates'])
                        if form_text.structured(rows):
                            rows=form_text.inset(pic,rows,self.trace['candidates'],progress)
                            rows=form_text.small_fields(pic,rows,self.trace['candidates'])
                if lang in ('일본어','자동') and mode==0 and not hand:
                    import page_flow
                    if provider==0 and progress.precise:
                        import comic_recovery
                        rows=comic_recovery.reconcile(pic,rows,views or [],progress)
                        import ink_repair
                        rows=ink_repair.verify_tokens(pic,rows,views or [])
                    rows=page_flow.assign(pic,rows,self.trace,progress)
                    if provider==2 and lang=='일본어':
                        import print_crosscheck
                        rows=print_crosscheck.banners(pic,rows)
                if anchored:progress.precise=True
                if api:
                    self.done.emit((rows,None,None,None,[]));return
            if (fresh and tr is None and not excluded and not hand and provider==0
                    and styled==1 and lang=='일본어' and mode==0 and not forced):
                import print_proof
                rows=print_proof.audit(pic,rows,progress)
                import print_gaps
                rows=print_gaps.recover(pic,rows,progress,self.isInterruptionRequested)
                import press_ink,enclosed
                rows=press_ink.lettering_rows(pic,rows)
                rows=enclosed.reconcile(pic,rows,progress,self.isInterruptionRequested)
                import display_columns
                rows=display_columns.reconcile(pic,rows,progress,self.isInterruptionRequested)
            if fresh and not prior and provider in (0,2) and lang=='일본어' and mode==0 and not hand and tr is None and not excluded and not forced:
                import print_crosscheck
                rows=print_crosscheck.crosscheck_page(pic,rows,self.isInterruptionRequested)
            tr=prepared(rows,tr,mode,excluded,terms,memo,ck,forced)
            need=missing_rows(rows,tr,mode,excluded)
            if need:
                import source_guard
                original=[rows[i] for i in need]
                batch,locks=source_guard.protect(original)
                if api:
                    if not key:raise ValueError('외부 전송 확인이 필요합니다.')
                    import online
                    progress('OpenAI 번역 중  ·  '+model)
                    extra=quality.custom(' '.join(r[1] for r in batch),terms)
                    token=online.confirmed.set(getattr(self,'confirmation',None))
                    try:translated,usage=online.request(batch,key,model,extra) if extra else online.request(batch,key,model)
                    finally:online.confirmed.reset(token)
                elif provider==0:
                    try:
                        if all(isinstance(b,poster_map.PrintBox) for b,_,_ in batch):
                            translated=poster_map.translate(batch,progress,terms)
                        else:translated=vision.context_ko.translate(batch,progress,vision.lightweight,terms)
                    except (RuntimeError,OSError):
                        progress('정밀 번역을 완료하지 못해 내 PC 경량 번역으로 보완 중…')
                        translated=[None]*len(batch)
                else:translated=vision.lightweight(batch,progress)
                checked=completion.finish(original,translated,locks,progress,vision.lightweight,terms)
                if provider==2:
                    revised,checked=completion.rescue(pic,original,checked,progress,terms)
                    rows=list(rows)
                    for i,row in zip(need,revised,strict=True):rows[i]=row
                completion.recover_missing([rows[i] for i in need],checked,progress,terms or {})
                if provider==0:completion.finish_residual([rows[i] for i in need],checked,progress,terms or {})
                for i,text in zip(need,checked,strict=True):tr[i]=text
            rows=list(rows)
            row_delivery.ensure(rows,tr,enabled_rows(rows,mode,excluded),progress,vision.lightweight,terms or {},drafts,pic,need)
            local_check=provider==0 and lang in ('일본어','자동') and mode==0
            if local_check and need:
                import delivery_checks
                delivery_checks.proof(rows,tr,need,terms,progress)
                if any(isinstance(q,poster_map.PrintBox) for q,_,_ in rows):
                    import print_terms
                    print_terms.polish(rows,tr,need,terms)
                for i in need:
                    if rows[i][2]=='일본어' and not isinstance(tr[i],row_delivery.Pending):
                        revised=delivery_checks.yen(rows[i][1],tr[i],terms or {})
                        revised=delivery_checks.quantity_units(rows[i][1],revised,terms or {})
                        if revised!=tr[i]:
                            coverage_log.event('currency',index=i)
                            tr[i]=revised
                if not hand and not all(isinstance(q,poster_map.PrintBox) for q,_,_ in rows):
                    import form_text
                    form_text.polish(rows,tr,need,terms or {},progress)
                    import heading_terms
                    heading_terms.verify(rows,tr,need,terms or {},progress)
                    import dialogue_check
                    dialogue_check.apply(rows,tr,need,terms or {},progress)
                    import short_copy
                    short_copy.review(pic,rows,tr,need,terms or {},progress)
                    for i in need:
                        source=rows[i][1]
                        if type(tr[i])!=str or quality.custom(source,terms or {}):continue
                        t=re.sub(r'\s+([!?.,])',r'\1',tr[i])
                        t=re.sub(r'(?<=\d) +(주년|종|세트|권|개)(?= |$)',r'\1',t)
                        t=re.sub(r'(?<=[가-힣]) +(의|로|으로|에서|까지|부터|를|을)(?= |$)',r'\1',t)
                        if 'や' in source:t=re.sub(r'(?<=[가-힣]) +(이나|나)(?= |$)',r'\1',t)
                        if re.match(r'^[¥￥]\s*\d',source) and len(re.findall(r'\d[\d,]*',source))==1 and not re.search('원화|ウォン|₩',source):
                            t=re.sub(r'(?<=\d)\s*원(?=[ (.,!]|$)','엔',t)
                            if '엔' not in t and not re.search('[¥￥]',t):
                                t=re.sub(r'(\d[\d,]*)',r'\1엔',t,count=1)
                        tr[i]=t
            self.response=rows,list(tr),usage
            if styled==API_COMPOSE:
                self.done.emit((rows,tr,None,usage,[]))
                return
            progress('한글 합성 중')
            import page_flow
            visible=visible_text(rows,tr,mode,excluded)
            image,fallback=page_flow.render(pic,rows,tr,visible,need,styled,family,mode,local_check,
                hand,not excluded and not forced,terms,progress,self.trace,lambda:enabled_rows(rows,mode,excluded))
            self.response=rows,list(tr),usage
            self.done.emit((rows,tr,image,usage,fallback))
        except (ValueError,RuntimeError) as e:self.fail.emit(str(e)[:160])
        except Exception as e:self.fail.emit('처리 실패 · '+type(e).__name__+' · '+str(e)[:110])
        finally:
            if 'nllb_token' in locals():vision.allow_nllb.reset(nllb_token)
            if 'ocr_token' in locals():vision._ocr_memo.reset(ocr_token)
            if 'model_token' in locals():local_engine.allow_model.reset(model_token)
            if 'trace_token' in locals():coverage_log.close(trace_token)
            if 'draft_token' in locals():quality.drafts.reset(draft_token)

from dot_controls import Tools
import dot_ui
from PySide6.QtCore import QEvent,QSignalBlocker

class Notice(QLabel):
    def setText(self,t):
        super().setText(t)
        if self.parentWidget():self.parentWidget().setVisible(bool(t))

class Lens(Tools,QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE);self.resize(1080,740);self.setMinimumSize(840,550)
        self.setAcceptDrops(True)
        self.settings=QSettings('Hannun','ScreenLensKO')
        self.apiKey='';self.model=self.settings.value('model','gpt-6.1-terra')
        self.apiDraft=None;self.busy=False;self.selections=[];self.popup=None;self.pic=None;self.result=None
        self.box=None;self.cache={};self.zoom=0;self.enlarged=None;self.worker=None;self.pending=None
        self.excluded={};self.applied=None
        self.hot=label('Ctrl + Alt + S','muted')
        self.family=self.settings.value('family','')
        self.typeBtn=button('글꼴',self.chooseType)
        self.typeBtn.setToolTip(self.family or '원본에 맞춰 한글 글꼴과 굵기 자동 선택')
        self.hand=QCheckBox('손글씨')
        self.hand.setToolTip('일본어 가로 필기나 세로 대사를 내 PC의 이미지 모델로 읽습니다. 방향별로 나눠 캡처하세요.')
        self.logoBox=combo(['로고 · 이미지 번역','로고 · 하단 표시','로고 · 번역 안 함'])
        self.logoBox.setCurrentIndex(int(self.settings.value('logoMode',0)))
        self.logoBox.setToolTip('이미지 번역은 원래 위치에 한글을 넣습니다. 하단 표시는 결과 창에만 표시합니다.\n번역 안 함은 인식된 로고를 번역 요청에서도 제외합니다.')
        self.phraseBtn=button('문구 선택',self.choosePhrases)
        self.phraseBtn.setToolTip('인식한 문구별로 번역 여부를 정합니다. 체크를 풀면 원본을 유지합니다.')
        self.conf=button('AI 설정',self.setup)
        self.cap=button('영역 캡처',self.snip,'primary')
        self.pasteBtn=button('붙여넣기   Ctrl+V',self.paste)
        self.openBtn=button('파일 열기',self.openFile)
        self.lang=combo(['자동','일본어','영어','중국어'])
        self.provider=combo(['내 PC · 정밀','OpenAI API','내 PC · 경량'])
        self.provider.setToolTip('정밀은 GPU에서 문맥을 고려해 번역합니다. 경량은 CPU 번역을 사용합니다. 두 방식 모두 외부 전송이 없습니다.')
        import local_engine
        self.specWarnings=set()
        preferred=self.settings.value('localProvider','')
        if (preferred=='light' or not local_engine.available()
                or (preferred!='precise' and pc_specs.advice('precise',pc_specs.machine()))):
            self.provider.setCurrentIndex(2)
        self.styleBox=combo(['빠른 덮어쓰기','맞춤 합성','AI 배경 복원','반투명 자막','유료 API 합성','API 전체 번역·합성'])
        self.lang.setCurrentIndex(int(self.settings.value('lang',0)))
        saved=int(self.settings.value('style',1 if self.provider.currentIndex()==0 else 0))
        self.styleBox.setCurrentIndex(saved if 0<=saved<API_COMPOSE else 0)
        self.beforeWhole=self.styleBox.currentIndex()
        self.inplace=QCheckBox('캡처 위치에 표시');self.inplace.setToolTip('결과 위에서 왼쪽 꾹 누르기 → 원본   ·   오른쪽 클릭 → 번역기   ·   Esc → 닫기');self.inplace.setChecked(self.settings.value('float','1')=='1')
        self.translate=button('번역 보기',self.begin,'dark')
        self.view=QScrollArea();self.view.setAlignment(Qt.AlignCenter);self.view.setFrameShape(QFrame.NoFrame)
        self.preview=label('');self.preview.setAlignment(Qt.AlignCenter);self.view.setWidget(self.preview)
        self.initTools();self.forced=set();self.selecting=False
        self.displayRows=self.displayTr=None;self.checkNeeded=set();self.unplaced=set()
        self.caption=label('')
        self.caption.setTextFormat(Qt.PlainText)
        self.caption.setWordWrap(True)
        self.caption.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.caption.setStyleSheet('color:#076555;font-weight:600;')
        self.caption.hide()
        self.bar=QProgressBar();self.bar.setRange(0,0);self.bar.setFixedHeight(4);self.bar.hide()
        self.note=Notice();self.note.setObjectName('muted');self.note.setWordWrap(True);self.note.setMinimumWidth(238);self.note.setMinimumHeight(36)
        self.compare=button('원본 꾹 누르기',lambda:None)
        self.compare.pressed.connect(lambda:self.display(True));self.compare.released.connect(self.display)
        self.copy=button('결과 복사',self.copyResult)
        self.save=button('PNG 저장',self.saveResult)
        self.fit=button('100%',self.toggle)
        self.fit.setToolTip('화면 맞춤 → 100% → 200% 순서로 바꿉니다. 작은 이미지의 한글은 확대할 때 다시 그립니다.')
        self.clear=button('비우기',self.reset)
        self.cancellable=button('처리 취소',self.cancel);self.cancellable.hide()
        self.provider.currentIndexChanged.connect(self.providerChanged)
        self.lang.currentIndexChanged.connect(self.languageChanged)
        self.styleBox.currentIndexChanged.connect(self.styleChanged)
        self.logoBox.currentIndexChanged.connect(self.logoChanged)
        self.hand.toggled.connect(self.handChanged)
        self.inplace.toggled.connect(lambda x:self.settings.setValue('float','1' if x else '0'))
        self.filter=KeyFilter(self);QApplication.instance().installNativeEventFilter(self.filter)
        self.registered=False
        for char in 'SQZ':
            if C.windll.user32.RegisterHotKey(None,5921,0x4003,ord(char)):
                self.registered=True;self.hot.setText('Ctrl + Alt + '+char);break
        if not self.registered:self.hot.setText('버튼으로 캡처')
        self.ui=dot_ui.Layout(self);self.ui.wire()
        self.setWindowTitle(TITLE)
        self.hand.toggled.connect(self.ui.refreshChoices)
        self.logoBox.currentIndexChanged.connect(self.ui.refreshChoices)
        for shortcut,action in [('Ctrl+O',self.openFile),('Ctrl+V',self.paste),('Ctrl+C',self.copyResult),('Ctrl+S',self.saveResult),('Esc',self.cancel)]:
            QShortcut(QKeySequence(shortcut),self,activated=action)
        self.controls(False)
        if not self.nllbEnabled():
            self.note.setText('NLLB 사용 안 함 / PC 정밀 또는 API를 선택하세요. 전체 API는 PC 모델 없이 사용할 수 있습니다.')
        elif self.needsModels():
            self.note.setText('처음이라면 PC 모델 설치에서 경량 번역을 선택하세요. 전체 API만 사용하면 설치를 생략할 수 있습니다.')

    def needsModels(self):
        import model_store
        return bool(model_store.inventory('light' if self.nllbEnabled() else 'ocr')[0])

    def nllbEnabled(self):
        return self.settings.value('allowNllb','1')=='1'

    def modelMode(self):
        if self.wholeApi() or (self.provider.currentIndex()==1 and not self.hand.isChecked()):return 'ocr'
        if not self.nllbEnabled():
            return 'context' if self.provider.currentIndex()==0 or self.hand.isChecked() else 'ocr'
        if self.provider.currentIndex()==0 or self.hand.isChecked():return 'precise'
        return 'light'

    def manageModels(self):
        import pc_setup,model_store
        mode=self.modelMode()
        if self.styleBox.currentIndex()==2 and not model_store.inventory(mode)[0]:mode='restore'
        pc_setup.open_manager(self,mode)

    def usePC(self,mode):
        if self.busy or self.loop or mode in ('hand','ocr'):return
        if mode=='context':mode='precise'
        if self.result is not None or self.apiDraft is not None:
            self.note.setText('파일 검사를 마쳤습니다. 현재 결과를 저장하고 닫은 뒤 PC 모델을 선택하세요.')
            return
        provider=self.provider.currentIndex() if mode=='restore' else (0 if mode=='precise' else 2)
        if provider==1:provider=2
        if not self.nllbEnabled() and provider==2:
            self.note.setText('NLLB 사용 안 함 / PC 정밀 또는 API를 직접 선택하세요.')
            return
        style=2 if mode=='restore' else int(provider==0)
        with QSignalBlocker(self.styleBox),QSignalBlocker(self.provider),QSignalBlocker(self.hand):
            self.provider.setCurrentIndex(provider)
            self.styleBox.setCurrentIndex(style)
            self.hand.setChecked(False)
        self.settings.setValue('localProvider','precise' if provider==0 else 'light')
        if style==2:self.settings.setValue('style',style)
        elif hasattr(self.settings,'remove'):self.settings.remove('style')
        else:self.settings.pop('style',None)
        self.beforeWhole=style
        self.ui.refreshChoices()
        self.invalidate()
        self.controls(False)
        self.note.setText('PC 번역 준비 완료. '+('번역 보기를 누르세요.' if self.pic else '이미지를 열거나 화면을 캡처하세요.'))
    def eventFilter(self,obj,event):
        if event.type()==QEvent.Resize and self.pic and not self.zoom:
            QTimer.singleShot(0,self.display)
        return super().eventFilter(obj,event)
    def wholeApi(self):return self.styleBox.currentIndex()==API_WHOLE
    def showSpecs(self):
        QMessageBox.information(self,'내 PC 사양과 권장 사양',pc_specs.report())

    def checkSpecs(self):
        pc=pc_specs.machine()
        if self.wholeApi():mode='api'
        elif self.provider.currentIndex()==0 or self.hand.isChecked():mode='precise'
        elif self.styleBox.currentIndex()==2:mode='restore'
        else:mode='light'
        if mode=='precise':
            problem=pc_specs.cuda_problem(pc)
            if problem:
                self.failed(problem+' 손글씨를 끄고 내 PC · 경량을 선택하세요.')
                return False
        warning=pc_specs.advice(mode,pc)
        if warning and mode not in self.specWarnings:
            msg=pc_specs.PROFILES[mode].describe()+'\n\n'+pc.summary()+'\n'+warning
            msg+='\n\n속도가 느려지거나 메모리 부족으로 중단될 수 있습니다. 계속할까요?'
            if self.loop or QMessageBox.warning(self,'사양 확인',msg,QMessageBox.Yes|QMessageBox.Cancel,QMessageBox.Cancel)!=QMessageBox.Yes:
                self.failed('사양 확인 필요 · 설정 → 내 PC 사양과 권장 사양을 확인하세요.')
                return False
            self.specWarnings.add(mode)
        return True
    def toggleWhole(self):
        if self.busy or self.loop or self.pic is not None:return
        if self.wholeApi():self.styleBox.setCurrentIndex(getattr(self,'beforeWhole',1))
        else:self.styleBox.setCurrentIndex(API_WHOLE)
    def paidStyle(self):return self.styleBox.currentIndex() in (API_COMPOSE,API_WHOLE)
    def usesApi(self):return self.provider.currentIndex()==1 or self.paidStyle()
    def controls(self,busy):
        self.busy=busy;self.bar.setVisible(busy);self.cancellable.setVisible(busy)
        self.logoBox.setEnabled(not busy)
        self.phraseBtn.setEnabled(not busy and bool(self.cache.get(self.sourceKey())))
        for w in (self.openBtn,self.pasteBtn,self.cap,self.lang,self.provider,self.conf,self.typeBtn,self.hand,self.styleBox,self.inplace):w.setEnabled(not busy)
        if self.paidStyle():self.typeBtn.setEnabled(False)
        if self.wholeApi():
            for w in (self.provider,self.hand):w.setEnabled(False)
            self.logoBox.setEnabled(not busy and self.pic is None)
        for w in (self.compare,self.copy,self.save):w.setEnabled(not busy and self.result is not None)
        for w in (self.translate,self.clear,self.fit):w.setEnabled(not busy and self.pic is not None)
        self.toolsEnabled(busy)
    def reset(self):
        self.apiDraft=None
        self.memo.clear();self.prior=self.lastArea=self.pending=None;self.displayTr=self.displayRows=None;self.unplaced=set();self.checkNeeded=set()
        self.caption.clear();self.caption.setToolTip('');self.caption.hide()
        self.excluded.clear();self.applied=None
        self.pic=self.result=self.original=self.box=self.enlarged=None;self.cache.clear();self.controls(False)
        self.preview.clear();self.note.setText('')
    def editSource(self):
        if self.pic is None or self.loop or self.busy or self.wholeApi():return
        if self.result and self.applied and self.displayRows:
            return self.displayRows,self.displayTr,self.applied,self.rowKey,self.cacheKey
        # Local painting can fail even after a paid translation succeeded.
        # Only reuse the exact cached language, provider and selection.
        rk=self.sourceKey()
        provider=self.provider.currentIndex()
        ck=(rk,self.model if provider==1 else provider)
        rows,tr=self.cache.get(rk),self.cache.get(ck)
        applied=self.logoBox.currentIndex(),frozenset(self.excluded.get(rk,()))
        if rows and tr and len(rows)==len(tr) and not missing_rows(rows,tr,*applied):
            return rows,tr,applied,rk,ck
    def paidEdit(self):
        import api_composite
        if self.wholeApi():return self.begin()
        api_composite.start(self)
    def apiContext(self):
        key=self.sourceKey()
        return (key,self.styleBox.currentIndex(),self.provider.currentIndex(),
                self.logoBox.currentIndex(),frozenset(self.excluded.get(key,())))
    def reviewApi(self):
        import api_composite
        api_composite.reopen(self)
    def finishEdit(self):
        import api_composite
        api_composite.finish(self)
    def setup(self):
        d=QDialog(self);d.setWindowTitle('OpenAI 연결');d.setMinimumWidth(465);v=QVBoxLayout(d);v.setSpacing(13)
        v.addWidget(label('OpenAI API','logo'))
        v.addWidget(label('번역은 글만, 유료 API 합성은 이미지 전체와 글을 전송합니다.\n동일한 키를 쓰며 각각 전송 전 비용을 확인합니다.'))
        import api_meter
        model=combo(list(api_meter.DEFAULT));model.setEditable(True);model.setCurrentText(self.model);v.addWidget(model)
        key=QLineEdit();key.setEchoMode(QLineEdit.Password);key.setPlaceholderText('기존 키 유지 · 변경하려면 새 키 입력' if KEY.exists() or self.apiKey else 'OpenAI API 키  sk-…');v.addWidget(key)
        remember=QCheckBox('Windows 사용자 계정으로 보호해 이 PC에 저장');remember.setChecked(KEY.exists());v.addWidget(remember)
        info=label('아래 키는 번역과 합성 공용입니다. 합성 모델은 전송 전에 별도로 선택합니다.','muted');v.addWidget(info)
        def erase():
            KEY.unlink(missing_ok=True);self.apiKey='';key.clear();remember.setChecked(False);key.setPlaceholderText('새 키 입력');info.setText('저장 키를 삭제했습니다.')
        def apply():
            import re
            modelname=model.currentText().strip()
            if modelname.startswith('sk-') or not re.fullmatch('[a-zA-Z0-9._-]{2,80}',modelname):return info.setText('모델 이름을 확인해 주세요.')
            try:
                k=key.text().strip() or self.getKey()
                if k and (not k.startswith('sk-') or not k.isascii() or not k.isprintable() or ' ' in k):return info.setText('키 형식을 확인하세요.')
                if k and remember.isChecked():
                    HOME.mkdir(parents=True,exist_ok=True);tmp=KEY.with_suffix('.tmp');tmp.write_bytes(protect(k.encode()));tmp.replace(KEY)
                elif not remember.isChecked():KEY.unlink(missing_ok=True)
                self.apiKey=k;self.model=modelname;self.settings.setValue('model',self.model);d.accept()
            except Exception:info.setText('키 보호에 실패했습니다. 키 삭제 후 다시 등록해 주세요.')
        v.addLayout(row(button('키 삭제',erase),None,button('취소',d.reject),button('적용',apply,'primary')))
        return d.exec()
    def getKey(self):
        return self.apiKey or (protect(KEY.read_bytes(),True).decode() if KEY.exists() else '')
    def providerChanged(self):
        if self.provider.currentIndex()==0 and pc_specs.cuda_problem(pc_specs.machine()):
            self.provider.setCurrentIndex(2)
            self.note.setText(pc_specs.cuda_problem(pc_specs.machine())+' 경량을 선택했습니다.')
            return
        # Apply the provider's suggested style only until an explicit choice.
        if self.settings.value('style',None) is None and self.provider.currentIndex() in (0,2) and not self.paidStyle():
            with QSignalBlocker(self.styleBox):
                self.styleBox.setCurrentIndex(1 if self.provider.currentIndex()==0 else 0)
            self.beforeWhole=self.styleBox.currentIndex()
        if self.provider.currentIndex() in (0,2):
            self.settings.setValue('localProvider','light' if self.provider.currentIndex()==2 else 'precise')
        self.ui.refreshChoices()
        self.note.setText(['내 PC에서 문맥을 읽고 번역합니다.','API 사용료 별도  ·  전송 전 인식 문장을 확인합니다.','내 PC에서 경량 번역을 사용합니다.'][self.provider.currentIndex()])
        self.invalidate();self.controls(False)
    def languageChanged(self):
        self.settings.setValue('lang',self.lang.currentIndex());self.invalidate()
    def invalidate(self):
        self.applied=None
        self.caption.hide()
        if self.pic is not None:
            self.result=self.enlarged=None;self.display();self.controls(False);self.note.setText('설정을 변경했습니다. 번역 보기를 누르세요.')
    def styleChanged(self):
        if not self.wholeApi():self.beforeWhole=self.styleBox.currentIndex()
        if not self.paidStyle():self.settings.setValue('style',self.styleBox.currentIndex())
        self.controls(self.busy)
        if self.busy:return
        if self.pic is not None and (self.result is not None or self.paidStyle()):return self.begin()
        if self.wholeApi():self.note.setText('원본 전체를 OpenAI에서 읽고 번역·합성합니다. 전송 전에 비용을 확인합니다.')
        elif self.paidStyle():self.note.setText('선택한 엔진으로 번역한 뒤 원본 전체와 문구를 OpenAI로 보내 합성합니다. 전송 전 비용 확인')
        elif self.pic is None:self.note.setText('')
    def sourceKey(self):
        # A lightweight read must never suppress the visual cross-check when
        # switching to a precise provider on the same screenshot.
        if self.wholeApi():return self.lang.currentText()+'·전체 API'
        printing=(self.provider.currentIndex()==0 and self.styleBox.currentIndex() in (1,API_COMPOSE)
                  and self.lang.currentText()=='일본어' and not self.hand.isChecked()
                  and self.logoBox.currentIndex()==0)
        return (self.lang.currentText()+('·손글씨' if self.hand.isChecked() else '')
                +('·경량' if self.provider.currentIndex()==2 else '')
                +('·인쇄물 대조' if printing else ''))
    def logoChanged(self):
        self.settings.setValue('logoMode',self.logoBox.currentIndex())
        if self.result is not None:self.begin()
    def choosePhrases(self,from_prompt=False):
        if self.busy:return
        k=self.sourceKey()
        rows=self.cache.get(k)
        if not rows:return
        from phrase_picker import pick
        provider=self.provider.currentIndex()
        tr=self.cache.get((k,self.model if provider==1 else provider))
        prev=self.excluded.get(k,set())
        chosen=pick(self,rows,tr or ['']*len(rows),set(prev),self.logoBox.currentIndex())
        if chosen is None:
            if from_prompt:self.failed('외부로 전송하지 않았습니다.')
            return
        self.excluded[k]=chosen
        if from_prompt or chosen!=prev or self.result is None:self.begin()
    def chooseType(self):
        if self.busy:return
        from type_picker import pick
        selected=pick(self,self.family,button,label,row,pix)
        if selected==self.family:return
        self.family=selected
        self.typeBtn.setToolTip(selected or '원본에 맞춰 한글 글꼴과 굵기 자동 선택')
        self.settings.setValue('family',selected);self.ui.update()
        if self.result is not None:self.begin()
    def handChanged(self):
        if self.hand.isChecked() and pc_specs.cuda_problem(pc_specs.machine()):
            self.hand.setChecked(False)
            self.note.setText(pc_specs.cuda_problem(pc_specs.machine())+' 손글씨를 켤 수 없습니다.')
            return
        self.invalidate()
        self.controls(False)
        if self.hand.isChecked():
            self.note.setText('일본어 가로 필기 또는 세로 대사를 캡처하세요.'+(' 현재 그림은 번역 보기를 누르세요.' if self.pic else ''))
        elif not self.pic:self.providerChanged()
    def openFile(self):
        if self.busy or self.loop:return
        f,_=QFileDialog.getOpenFileName(self,'이미지 열기','','이미지 (*.jpg *.jpeg *.png *.webp *.bmp *.gif *.tif *.tiff)')
        if f:self.load(f)
    def load(self,f):
        try:
            with Image.open(f) as img:
                if img.width*img.height>48000000:raise ValueError()
                img=ImageOps.exif_transpose(img).convert('RGBA')
                a=Image.new('RGB',img.size,'white');a.paste(img,mask=img.getchannel('A'));self.acceptPic(a)
        except Exception:self.note.setText('파일을 열지 못했습니다. 이미지 형식과 크기를 확인하세요.')
    def paste(self):
        if self.busy or self.loop:return
        cb=QApplication.clipboard();q=cb.image()
        if not q.isNull():self.acceptPic(photo(q));return
        m=cb.mimeData()
        if m and m.hasUrls() and m.urls()[0].isLocalFile():self.load(m.urls()[0].toLocalFile());return
        self.note.setText('클립보드에 이미지가 없습니다. 이미지 복사 후 다시 시도하세요.')
    def dragEnterEvent(self,e):
        if not self.loop and not self.busy and e.mimeData().hasUrls() and e.mimeData().urls()[0].isLocalFile():e.acceptProposedAction()
    def dropEvent(self,e):
        if not self.loop and not self.busy:self.load(e.mimeData().urls()[0].toLocalFile())
    def snip(self):
        if self.busy or self.selecting or self.loop or self.again or self.selections or QApplication.activeModalWidget():return
        self.selecting=True
        if self.popup:self.unfloat(False)
        self.hide();QTimer.singleShot(210,self.screens)
    def screens(self):
        if self.selections:return
        self.selections=[Select(self,s) for s in QApplication.screens()]
        if not self.selections or any(w.shot.isNull() for w in self.selections):
            self.abort();self.note.setText('캡처할 수 없습니다. Windows 캡처 도구로 복사 후 Ctrl+V를 눌러 주세요.');return
        for w in self.selections:w.show();w.raise_()
        for w in self.selections:
            if w.geometry().contains(QCursor.pos()):w.activateWindow()
    def restore(self):
        self.showNormal();self.raise_();self.activateWindow()
    def abort(self):
        for w in self.selections:w.hide();w.deleteLater()
        self.selecting=False;self.selections=[];self.restore()
    def taken(self,pic,area):
        self.abort();self.acceptPic(pic,area)
    def acceptPic(self,pic,box=None):
        if self.busy:return
        if pic.width*pic.height>48000000:return self.failed('이미지가 4,800만 픽셀을 초과합니다.')
        same=box is not None and box==self.box and self.pic is not None and self.pic.size==pic.size
        self.prior=(self.pic,self.cache[self.sourceKey()]) if same and not self.hand.isChecked() and self.cache.get(self.sourceKey()) else None
        if not same and not self.remember:self.memo.clear()
        if box is not None:self.lastArea=QRect(box)
        self.forced.clear();self.staged=self.displayTr=self.displayRows=None
        self.excluded.clear();self.applied=None
        self.caption.hide()
        self.apiDraft=None
        self.pic=pic;self.original=pix(pic);self.box=box;self.cache={};self.result=self.enlarged=None;self.zoom=0;self.fit.setText('100%')
        self.display();self.begin()
    def begin(self):
        if self.busy or self.pic is None:return
        if self.paidStyle() and self.loop:return self.pause()
        if not self.wholeApi():
            import model_store
            if not self.nllbEnabled() and self.provider.currentIndex()==2:
                return self.failed('경량 번역에는 NLLB가 필요합니다. 설정에서 비영리 모델을 켜거나 PC 정밀 또는 API를 직접 선택하세요.')
            mode=self.modelMode()
            if model_store.inventory(mode)[0] or (self.styleBox.currentIndex()==2 and model_store.inventory('restore')[0]):
                self.ui.refreshModels()
                return self.failed('오른쪽 위 PC 모델에서 필요한 파일을 설치한 뒤 번역 보기를 누르세요. 원본은 그대로 유지됩니다.')
        if not self.checkSpecs():return
        if self.wholeApi():
            import api_composite
            self.controls(False)
            return api_composite.start(self,whole=True)
        lang=self.lang.currentText();provider=self.provider.currentIndex();api=provider==1
        self.rowKey=self.sourceKey()
        mode=self.logoBox.currentIndex()
        excluded=frozenset(self.excluded.get(self.rowKey,()))
        self.cacheKey=(self.rowKey,self.model if api else provider)
        rows=self.cache.get(self.rowKey);tr=self.cache.get(self.cacheKey)
        import quality
        if rows:tr=prepared(rows,tr,mode,excluded,self.terms,self.memo,self.cacheKey,self.forced)
        key='';confirmation=None
        if api and rows and missing_rows(rows,tr,mode,excluded):
            try:
                if not self.getKey() and not self.setup():return self.failed('AI 요청을 취소했습니다.')
                key=self.getKey()
            except Exception:return self.failed('설정 → API 키 및 모델에서 키를 다시 등록하세요.')
            if not key:return self.failed('설정 → API 키 및 모델에서 API 키를 입력해 주세요.')
            self.cacheKey=(self.rowKey,self.model)
            tr=prepared(rows,self.cache.get(self.cacheKey),mode,excluded,self.terms,self.memo,self.cacheKey,self.forced)
            need=missing_rows(rows,tr,mode,excluded)
            if not need:return self.begin()
            d=QMessageBox(self);d.setWindowTitle('외부 전송 확인');d.setTextFormat(Qt.PlainText)
            d.setText(f'선택한 {len(need)}줄을 OpenAI로 보내 번역할까요?\n{self.model}  /  API 비용 발생  /  이미지 전송 없음\n'+
                ('설치된 비영리 NLLB로 누락을 보완할 수 있습니다.' if self.nllbEnabled() else '비영리 NLLB 사용 안 함'))
            import source_guard
            outgoing,locks=source_guard.protect([rows[i] for i in need])
            details='\n'.join(s for _,s,_ in outgoing)
            if locks:details='영문 보존용 식별자를 사용합니다.\n'+details
            extra=quality.custom(' '.join(s for _,s,_ in outgoing),self.terms)
            if extra:details+='\n\n사용자 사전\n'+'\n'.join(k+' = '+v for k,v in extra.items())
            import online,api_meter
            try:body=online.prepare(outgoing,self.model,extra)
            except ValueError as exc:return self.failed(str(exc))
            expected=online.quote(body)
            rate=api_meter.rates(self.model,self.prices)
            cost=api_meter.amount(expected,rate)
            confirmation=body,dict(self.prices)
            d.setInformativeText('예상  '+api_meter.describe(expected,cost)+'\n문자 수 기준 추정 · 출력 한도 8,192 토큰 · 실제 비용과 다를 수 있습니다.\n'+self.budget()+'세부 정보에서 전송할 문장과 사전 항목을 확인하세요.')
            d.setDetailedText(details);d.setStandardButtons(QMessageBox.Yes|QMessageBox.Cancel);d.setDefaultButton(QMessageBox.Cancel)
            select=d.addButton('문구 선택',QMessageBox.ActionRole)
            reply=d.exec()
            if d.clickedButton() is select:
                QTimer.singleShot(0,lambda:self.choosePhrases(from_prompt=True))
                return
            if reply!=QMessageBox.Yes:return self.failed('외부로 전송하지 않았습니다.')
            if cost is None:
                self.costs()
                if api_meter.amount(expected,api_meter.rates(self.model,self.prices)) is None:
                    return self.failed('번역 단가 미설정 · 전송하지 않았습니다.')
                return self.begin()
        self.controls(True);self.note.setText('글자 위치를 찾고 있습니다…');self.pending=None;self.error=None
        self.worker=Work((self.pic,lang,rows,tr,self.styleBox.currentIndex(),provider,key,self.model,self.family,self.hand.isChecked(),mode,excluded,dict(self.terms),dict(self.memo),self.cacheKey,set(self.forced),self.prior))
        self.worker.nllb=self.nllbEnabled() and (not api or not model_store.inventory('light')[0])
        self.worker.confirmation=confirmation
        self.worker.note.connect(self.note.setText);self.worker.done.connect(self.received);self.worker.fail.connect(self.errorText)
        self.worker.finished.connect(self.finish);self.worker.start()
    def received(self,data):self.pending=data
    def errorText(self,t):self.error=t
    def failed(self,t):
        self.forced.clear();self.prior=None
        if self.loop and t.startswith('글자를 찾지'):
            if self.isHidden() or self.isMinimized():self.showNormal()
            self.note.setText('자동 번역 중 · 글자를 기다리고 있습니다.')
            self.controls(False);self.tick.start(self.seconds*1000);return
        if self.loop:self.pause()
        if self.staged:
            self.cache,self.rowKey,self.cacheKey=self.staged;self.staged=None
        if self.result is not None and self.applied:
            mode,excluded=self.applied
            self.logoBox.blockSignals(True)
            self.logoBox.setCurrentIndex(mode)
            self.logoBox.blockSignals(False)
            self.settings.setValue('logoMode',mode)
            self.excluded[self.rowKey]=set(excluded)
        self.controls(False);self.note.setText(t)
    def finish(self):
        self.forced.clear();self.prior=None
        import quality
        if self.worker.response:
            rows,tr,usage=self.worker.response
            self.cache[self.rowKey]=rows;self.cache[self.cacheKey]=tr
            self.staged=None
            if usage is not None:self.account(self.model,usage)
            scope=memo_scope(rows,self.cacheKey)
            for i,t in enumerate(tr):
                if t and t!=rows[i][1]:
                    self.memo[scope,quality.cachetag(rows,i)]=t
            while len(self.memo)>500:self.memo.popitem(last=False)
        trace=getattr(self.worker,'trace',None) or {}
        stop=self.worker.isInterruptionRequested();self.worker.deleteLater();self.worker=None;self.controls(False)
        if stop:return self.failed('취소했습니다.'+(' 이미 보낸 API 요청은 과금될 수 있습니다.' if self.provider.currentIndex()==1 else ''))
        if self.error or not self.pending:return self.failed(self.error or '다시 시도하세요.')
        rows,tr,image,usage,fallback=self.pending;self.pending=None
        self.cache[self.rowKey]=rows
        if tr is None:return self.begin()
        if self.styleBox.currentIndex()==API_COMPOSE:
            import api_composite
            applied=self.logoBox.currentIndex(),frozenset(self.excluded.get(self.rowKey,()))
            return api_composite.start(self,(rows,list(tr),applied,self.rowKey,self.cacheKey))
        first=self.result is None
        self.displayTr=list(tr);self.displayRows=rows;self.displayStyle=self.styleBox.currentIndex();self.displayFont=self.family
        self.cache[self.cacheKey]=tr;self.result=pix(image);self.enlarged=None
        mode=self.logoBox.currentIndex()
        excluded=frozenset(self.excluded.get(self.rowKey,()))
        self.applied=mode,excluded
        active=enabled_rows(rows,mode,excluded)
        import re
        import row_delivery
        pending={i for i in active if isinstance(tr[i],row_delivery.Pending)}
        self.unplaced=set(fallback)
        lower={i for i in active if tr[i] and (i in fallback or (mode==1 and getattr(rows[i][0],'caption',False)))}
        self.checkNeeded={i for i in active if (not tr[i] or tr[i]==rows[i][1]) and re.search('[ぁ-ヿ一-鿿A-Za-z]',rows[i][1]) and not quality.direct(rows[i][1],{})}
        self.checkNeeded.update(i for i in active if quality.tone_warning(rows[i][1],tr[i]) or getattr(getattr(rows[i][0],'logo',None),'uncertain',False))
        self.checkNeeded.update(i for i in active if getattr(rows[i][0],'keep_name',False) or hasattr(rows[i][1],'initial')
                                 or isinstance(tr[i],row_delivery.Recovered))
        flagged={v['index'] for v in trace.get('rows',[]) if v['state'] in ('review','unchanged')}
        self.checkNeeded.update(flagged)
        painted=sum(v['state']=='painted' and v['index'] in active and v['index'] not in lower
                    and tr[v['index']]!=rows[v['index']][1] for v in trace.get('rows',[]))
        titles=[f'[{i+1}] {tr[i]}' for i in sorted(lower)]
        if pending:
            titles.insert(0,'번역 미완료  ·  문구 검토에서 확인할 줄 '+', '.join(str(i+1) for i in sorted(pending)))
        text='  ·  '.join(titles)
        self.caption.setText('하단 표시    '+text[:230]+('   … 다시 읽기에서 전체 보기' if len(text)>230 else ''))
        self.caption.setToolTip('  '.join(rows[i][1] for i in sorted(lower)))
        self.caption.setVisible(bool(titles))
        self.display();self.controls(False)
        count=f'선택 {len(active)} · 원위치 표시 {painted} · 하단 {len(lower)} · 전체 품질 미검증'
        if any(getattr(b,'microprint',False) for b,_,_ in rows):count+=' · 작은 글씨 일부 원문 유지'
        if fallback:count+=' · 미배치 번역은 저장 시 아래에 포함'
        if pending:count=f'미번역 {len(pending)} · '+count
        if self.checkNeeded-pending:count+=f' · 확인 {len(self.checkNeeded-pending)}'
        kept=sum(1 for i in self.checkNeeded if not tr[i] or tr[i]==rows[i][1])
        if kept and (painted or lower):count+=f' · 원문 유지 {kept}개 (문구 검토)'
        if not painted and not lower and self.checkNeeded:
            count+='  ·  번역을 확인하지 못해 원문 유지 · 문구 검토에서 다시 읽기'
        unresolved=set(trace.get('review',[]))
        hints=list(dict.fromkeys(v['source']+' / '+v['reason']+
                (f" / 왼쪽 {v['box'][0]}, 위 {v['box'][1]} px" if v.get('box') else '')
                for v in trace.get('candidates',[]) if v['id'] in unresolved))
        if trace.get('unassigned'):
            count+=f" · 원문 잔존 의심 {len(trace['unassigned'])}"
        if hints:
            count+=f' · 추가 판독 확인 {len(hints)}'
        self.note.setToolTip(('번역 영역과 일치하지 않은 판독 후보\n'+'\n'.join(hints)) if hints else '')
        if self.loop:count='자동 번역 중 · '+count
        if hasattr(usage,'receipt'):
            import api_meter
            count='번역 API · '+api_meter.describe(usage.receipt['used'],usage.receipt['cost'])+'  /  '+count
        elif usage:count+=f'  ·  {usage} 토큰'
        self.note.setText(count)
        self.record()
        if first:self.showCapture()
    def present(self):
        if self.popup:
            self.popup.show();self.popup.raise_()
            if self.loop:return
            self.popup.activateWindow()
            from PySide6.QtWidgets import QToolTip
            QToolTip.showText(self.popup.geometry().bottomLeft()+QPoint(0,6),'꾹 누르면 원본   ·   우클릭하면 번역기   ·   Esc 닫기',self.popup,QRect(),2600)
    def unfloat(self,show):
        if self.popup:self.popup.hide();self.popup.deleteLater();self.popup=None
        if show:self.restore()
        else:self.showMinimized()
    def display(self,before=False):
        if self.pic is None:return
        a=self.original if before or self.result is None else self.result
        side=self.side.isChecked() and self.result is not None and not before
        self.showingSide=side
        if not self.zoom:
            size=self.view.viewport().size()
            if side:size.setWidth(max(1,size.width()//2))
            a=a.scaled(size,Qt.KeepAspectRatio,Qt.SmoothTransformation)
        elif self.zoom==2:
            if before or self.result is None:
                a=a.scaled(a.size()*2,Qt.KeepAspectRatio,Qt.SmoothTransformation)
            else:
                if self.enlarged is None:
                    self.enlarged=a.scaled(a.size()*2,Qt.KeepAspectRatio,Qt.SmoothTransformation)
                a=self.enlarged
        if side and not a.isNull():
            pair=QPixmap(a.width()*2,a.height());p=QPainter(pair);p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawPixmap(a.rect(),self.original);p.drawPixmap(a.width(),0,a)
            if self.displayRows:
                sx,sy=a.width()/self.pic.width,a.height()/self.pic.height
                for i in self.unplaced|self.checkNeeded:
                    x,y,r,b=self.displayRows[i][0]
                    p.setPen(QPen(QColor('#d66c09' if i in self.unplaced else '#bd3661'),2,Qt.DashLine))
                    p.drawRect(QRect(round(sx*x),round(sy*y),round((r-x)*sx),round((b-y)*sy)))
            p.end();a=pair
        self.preview.setPixmap(a);self.preview.resize(a.size())
    def resizeEvent(self,e):
        super().resizeEvent(e)
        if hasattr(self,'ui'):self.ui.compact()
        QTimer.singleShot(0,self.display)
    def toggle(self):
        if self.pic is None:return
        modes=3 if self.pic.width*self.pic.height<=2500000 else 2
        self.zoom=(self.zoom+1)%modes
        self.fit.setText('화면 맞춤' if self.zoom==modes-1 else ('200%' if self.zoom else '100%'))
        self.display()
    def exportResult(self):
        if not self.applied:return self.result
        import completion,row_delivery
        mode,excluded=self.applied
        fallback=[(i,self.displayTr[i]) for i in enabled_rows(self.displayRows,mode,excluded)
                  if i in self.unplaced and self.displayTr[i] and self.displayTr[i]!=self.displayRows[i][1]
                  and not (mode==1 and getattr(self.displayRows[i][0],'caption',False))]
        fallback.extend((i,'번역 미완료') for i in enabled_rows(self.displayRows,mode,excluded)
                        if isinstance(self.displayTr[i],row_delivery.Pending))
        if not fallback:return self.result
        return pix(completion.append_notes(photo(self.result.toImage()),fallback))
    def copyResult(self):
        if self.result and not self.busy:QApplication.clipboard().setPixmap(self.exportResult());self.note.setText('결과 이미지를 복사했습니다.')
    def saveResult(self):
        if self.busy or not self.result:return
        default=screen_paths.save_folder(self.settings)/'스크린닷 번역.png'
        path,_=QFileDialog.getSaveFileName(self,'결과 저장',str(default),'PNG (*.png)')
        if path:
            from PySide6.QtCore import QSaveFile,QIODevice
            output=QSaveFile(path)
            if (output.open(QIODevice.WriteOnly) and self.exportResult().save(output,'PNG')
                    and output.commit()):
                self.settings.setValue('pngFolder',str(Path(path).parent))
                self.note.setText('저장했습니다.')
            else:
                if output.isOpen():
                    output.cancelWriting()
                    output.commit()  # Close and discard the cancelled write immediately.
                self.note.setText('저장에 실패했습니다. 기존 파일은 유지됩니다. 다른 위치나 이름을 선택하세요.')
    def cancel(self):
        if self.loop or self.again:self.pause()
        if self.popup:self.unfloat(False)
        elif self.worker:self.worker.requestInterruption();self.note.setText('현재 처리가 끝나면 취소됩니다.')
    def closeEvent(self,e):
        if getattr(self,'modelDialog',None) and self.modelDialog.job:
            self.modelDialog.reject();e.ignore();return
        if self.worker:self.cancel();e.ignore();return
        self.tick.stop();self.again=False
        for i in self.hotkeys:C.windll.user32.UnregisterHotKey(None,i)
        if self.registered:C.windll.user32.UnregisterHotKey(None,5921)
        QApplication.instance().removeNativeEventFilter(self.filter);QApplication.quit()

def app():
    a=QApplication(sys.argv);a.setQuitOnLastWindowClosed(False)
    a.setApplicationName('스크린닷')
    a.setApplicationVersion(VERSION)
    for face in ('malgun.ttf','malgunbd.ttf','seguiemj.ttf','seguisym.ttf','segoeui.ttf'):
        QFontDatabase.addApplicationFont(str(Path(os.environ['WINDIR'])/'Fonts'/face))
    a.setFont(QFont('Malgun Gothic',10))
    a.setStyleSheet((BASE/'lens.qss').read_text('utf8').replace('@down@',(BASE/'chevron.svg').as_posix()))
    return a
if __name__=='__main__':
    a=app();w=Lens();w.show();sys.exit(a.exec())
