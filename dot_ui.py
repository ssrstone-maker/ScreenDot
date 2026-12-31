"""Presentation only. The existing Lens controls own the translation settings and actions."""
from PySide6.QtCore import Qt, QSize, QRectF, QTimer, QEvent, QPoint
from PySide6.QtWidgets import (QFrame,QLabel,QWidget,QPushButton,QVBoxLayout,QHBoxLayout,
    QStackedWidget,QMenu,QSizePolicy,QApplication,QDialog)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtGui import QIcon,QPixmap,QPainter,QColor,QFont,QPen
from functools import lru_cache

TEAL='#087b69'
STUDIO='Small Lizard Studio'
# Preserve the saved style IDs and the worker's existing rendering modes.
STYLE_HELP=(
    '주변 색으로 원문을 덮고 번역을 표시합니다.',
    '글자 배치와 주변 색상, 무늬를 고려해 합성합니다.',
    '복잡한 배경은 PC의 LaMa 모델로 복원합니다. 별도 모델이 필요합니다.',
    '배경색을 추정하기 어려운 곳에 어두운 반투명 띠와 흰 글자를 사용합니다.',
    '선택한 엔진으로 번역한 뒤 원본 이미지와 원문, 번역문을 API로 보내 합성합니다.',
    '원본 이미지를 API로 보내 판독부터 번역과 배치까지 한 번에 요청합니다.',
)
INK='#374b56'
GLYPHS={
 'info':'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v6M12 7v.5',
 'capture':'M3 9V5a2 2 0 0 1 2-2h4m6 0h4a2 2 0 0 1 2 2v4m0 6v4a2 2 0 0 1-2 2h-4m-6 0H5a2 2 0 0 1-2-2v-4M8 12h8m-4-4v8',
 'paste':'M8 5H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2M9 3h6a1 1 0 0 1 1 1v3H8V4a1 1 0 0 1 1-1M8 12h8m-8 4h5',
 'folder':'M3 17V6a2 2 0 0 1 2-2h5l2.5 3H19a2 2 0 0 1 2 2v1M3 18l2-7h17l-2 8a1 1 0 0 1-1 1H5a2 2 0 0 1-2-2',
 'history':'M3 5v5h5M3.7 9A8.6 8.6 0 1 1 4 16M12 7v5l3 2',
 'options':'M3 6h4m4 0h10M3 12h11m5 0h2M3 18h3m5 0h10M7 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0M14 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0M7 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
 'settings':'M10 2h4l.6 2.5 2 .9 2.3-1.1 2.3 3.6-1.8 1.9.1 2.8 2 1.6-2.1 4-2.6-.7-2 1.3-.6 2.7h-4.4l-.6-2.7-2-1.3-2.6.7-2.1-4 2-1.6.1-2.8-1.8-1.9 2.3-3.6 2.3 1.1 2-.9ZM8.5 12a3.5 3.5 0 1 0 7 0 3.5 3.5 0 1 0-7 0',
 'save':'M12 3v12m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
 'copy':'M8 8h13v13H8zM4 16H3V3h13v1',
 'compare':'M3 5h18v14H3zM12 3v18',
 'original':'M2 12Q12 -3 22 12Q12 27 2 12M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0',
 'review':'M3 6h13M3 11h8M3 16h6m4-1a3.5 3.5 0 1 0 7 0 3.5 3.5 0 1 0-7 0m6 3 3 3',
 'close':'M6 6l12 12M18 6 6 18',
 'world':'M2.5 12a9.5 9.5 0 1 0 19 0 9.5 9.5 0 1 0-19 0M3 12h18M12 2.5Q4 12 12 21.5Q20 12 12 2.5',
 'pc':'M3 4h18v13H3zM12 17v4M8 21h8',
 'cloud':'M6 19a4.5 4.5 0 0 1-.7-9A7 7 0 0 1 19 11a4 4 0 0 1-1 8Z',
 'layers':'M2 8l10-5 10 5-10 5zM3 12l9 4.5 9-4.5M3 16l9 4.5 9-4.5',
 'repeat':'M4 11a8 8 0 0 1 13-5l3 3m0-6v6h-6m6 4a8 8 0 0 1-13 5l-3-3m0 6v-6h6',
 'play':'M6 4v16l13-8z','stop':'M5 5h14v14H5z',
 'zoom':'M3 10a7 7 0 1 0 14 0 7 7 0 1 0-14 0m12 5 6 6M7 10h6m-3 3V7',
 'down':'M6 9l6 6 6-6',
 'key':'M15 3a6 6 0 0 0-5 9L3 19v2h4l1-3h3l2-3a6 6 0 1 0 2-12m1 5h1',
 'cost':'M4 20V9m8 11V4m8 16v-8',
 'book':'M5 18V5a2 2 0 0 1 2-2h12v18H7a2 2 0 0 1 0-4h12M9 8h6',
}

def svg(inner,w,h):
    px=QPixmap(w*3,h*3);px.fill(Qt.transparent)
    p=QPainter(px)
    QSvgRenderer(('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 '+str(w)+' '+str(h)+'">'+inner+'</svg>').encode()).render(p)
    p.end();px.setDevicePixelRatio(3)
    return px

@lru_cache(None)
def icon(name,color=INK):
    return QIcon(svg(f'<path d="{GLYPHS[name]}" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/>',24,24))

def brand():
    return svg('<rect width="34" height="34" rx="10" fill="#087b69"/><path d="M8 14V9h6m6 0h6v5m-18 6v5h6m6 0h6v-5" stroke="white" stroke-width="2.5" stroke-linecap="round" fill="none"/><circle cx="17" cy="17" r="3.4" fill="#a7f5c9"/>',34,34)

def artwork():
    # Two tilted translation cards and a four-point sparkle.
    return svg("""
    <ellipse cx="112" cy="125" rx="75" ry="5" fill="#dce9e7"/>
    <g transform="rotate(-12 83 66)">
      <rect x="38" y="24" width="90" height="92" rx="19" fill="#d4e5e3"/>
      <rect x="38" y="20" width="90" height="92" rx="19" fill="#ffffff" stroke="#c1d6d4" stroke-width="1.6"/>
      <path d="M61 85L78 43h7l17 42H92l-4-11H74l-4 11zM77 66h9l-5-14z" fill-rule="evenodd" fill="#355367"/>
    </g>
    <g transform="rotate(9 147 77)">
      <rect x="102" y="35" width="88" height="88" rx="19" fill="#056352"/>
      <rect x="102" y="31" width="88" height="88" rx="19" fill="#09856f"/>
      <path d="M121 57h23q0 26-21 37l-5-7q15-8 16-22h-13ZM151 51h9v19h9v8h-9v22h-9z" fill="white"/>
    </g>
    <path fill="#28ac8a" d="M158 0Q159 13 172 14Q159 15 158 28Q157 15 144 14Q157 13 158 0"/>
    <path fill="#91cbbb" d="M25 57Q26 65 34 66Q26 67 25 75Q24 67 16 66Q24 65 25 57"/>
    <circle cx="196" cy="31" r="3.6" fill="#f3af55"/><circle cx="54" cy="13" r="3" fill="#abcac5"/>""",224,136)

def box(vertical=False,margin=(0,0,0,0),space=0,style=''):
    frame=QFrame();frame.setObjectName(style)
    layout=(QVBoxLayout if vertical else QHBoxLayout)(frame)
    layout.setContentsMargins(*margin);layout.setSpacing(space)
    return frame,layout

def text(s,kind):
    w=QLabel(s);w.setObjectName(kind);return w

def decorate(b,glyph,kind='quiet',size=17):
    b.setObjectName(kind);b.setCursor(Qt.PointingHandCursor)
    b.setIcon(icon(glyph,'#ffffff' if kind in ('fill','capture','primary') else INK))
    b.setIconSize(QSize(size,size))
    return b

def button(s,fn,glyph,kind='quiet'):
    b=QPushButton(s);b.clicked.connect(lambda:fn())
    return decorate(b,glyph,kind)

def separator():
    w=QFrame();w.setObjectName('rule');w.setFixedSize(1,18);return w

class Canvas(QFrame):
    def paintEvent(self,e):
        p=QPainter(self)
        p.fillRect(self.rect(),QColor('#f4f7f8'))
        p.setPen(QPen(QColor('#dce5e7'),1.5,Qt.SolidLine,Qt.RoundCap))
        p.drawPoints([QPoint(x,y) for y in range(12,self.height(),24) for x in range(12,self.width(),24)])
        p.end()

class BarButton(QPushButton):
    def paintEvent(self,e):
        super().paintEvent(e)
        p=QPainter(self)
        icon('down','#687a85').paint(p,self.width()-24,(self.height()-15)//2,15,15)
        p.end()

class Layout:
    def wire(self):
        host=self.host
        root=QVBoxLayout(host);root.setContentsMargins(0,0,0,0);root.setSpacing(0)
        top,t=box(False,(22,0,18,0),7,'mast');top.setFixedHeight(68);root.addWidget(top)
        mark=QLabel();mark.setPixmap(brand());host.setWindowIcon(QIcon(mark.pixmap()))
        t.addWidget(mark);t.addWidget(text('스크린닷','brandName'))
        self.inputs,actions=box(space=5)
        actions.addSpacing(12);actions.addWidget(separator());actions.addSpacing(12)
        actions.addWidget(decorate(host.cap,'capture','fill'))
        host.pasteBtn.setText('붙여넣기')
        actions.addWidget(decorate(host.pasteBtn,'paste'))
        actions.addWidget(decorate(host.openBtn,'folder'))
        host.cap.setToolTip(host.hot.text());host.pasteBtn.setToolTip('Ctrl + V');host.openBtn.setToolTip('Ctrl + O')
        t.addWidget(self.inputs);t.addStretch()
        t.addWidget(decorate(host.repeatBtn,'repeat'))
        t.addWidget(decorate(host.autoBtn,'play'))
        self.repeatRule=separator();t.addWidget(self.repeatRule)
        host.archiveBtn.setText('기록');t.addWidget(decorate(host.archiveBtn,'history'))
        self.models=button('PC 모델',host.manageModels,'pc')
        t.addWidget(self.models)
        self.cfg=button('설정',self.settingsMenu,'settings')
        t.addWidget(self.cfg)
        for w in (host.prefBtn,host.costBtn,host.conf,host.phraseBtn,host.reviewBtn,host.lang,host.provider,host.styleBox,host.hot):
            w.setParent(host);w.hide()
        body,bodyrow=box();root.addWidget(body,1)
        main,col=box(True,style='workspace');bodyrow.addWidget(main,1)
        self.stage=QStackedWidget();self.stage.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored);col.addWidget(self.stage,1)
        self.home=Canvas();self.stage.addWidget(self.home)
        home=QVBoxLayout(self.home);home.setContentsMargins(8,6,8,14);home.setSpacing(0)
        home.addStretch()
        self.image=QLabel();self.image.setPixmap(artwork());home.addWidget(self.image,0,Qt.AlignCenter)
        home.addSpacing(8);home.addWidget(text('이미지 번역','headline'),0,Qt.AlignCenter)
        self.lede=text('','lede')
        home.addSpacing(6);home.addWidget(self.lede,0,Qt.AlignCenter)
        home.addSpacing(20)
        sources,s=box(space=12)
        for target,glyph,shortcut in [(host.cap,'capture',host.hot.text() if host.registered else ''),(host.pasteBtn,'paste','Ctrl + V'),(host.openBtn,'folder','Ctrl + O')]:
            tile,v=box(True,space=9)
            b=button(target.text(),target.click,glyph,'capture' if target==host.cap else 'source')
            b.setFixedSize(142,46);b.setIconSize(QSize(19,19))
            v.addWidget(b)
            v.addWidget(text(shortcut,'shortcut'),0,Qt.AlignCenter)
            s.addWidget(tile)
        home.addWidget(sources,0,Qt.AlignCenter)
        home.addSpacing(16)
        choices,v=box(space=8)
        self.setup=button('PC 모델 설치',host.manageModels,'pc','primary')
        v.addWidget(self.setup)
        self.whole=button('전체 API 사용 / 유료',host.toggleWhole,'cloud')
        self.whole.setCheckable(True)
        self.whole.setToolTip('이미지를 열면 전송 전에 예상 비용을 확인합니다.')
        v.addWidget(self.whole)
        home.addWidget(choices,0,Qt.AlignCenter)
        self.guide=button('처음 사용 안내',self.showGuide,'book')
        home.addWidget(self.guide,0,Qt.AlignCenter)
        home.addStretch()
        home.addWidget(text('제작  '+STUDIO,'muted'),0,Qt.AlignCenter)
        host.view.setObjectName('artboard');host.view.viewport().setObjectName('sheet')
        host.view.viewport().installEventFilter(host)
        self.stage.addWidget(host.view)
        col.addWidget(host.caption);host.caption.setContentsMargins(20,5,20,4)
        self.strip,service=box(False,(18,4,15,4),8,'service')
        host.note.setMinimumSize(0,24);host.note.setTextFormat(Qt.PlainText)
        service.addWidget(host.note,1);service.addWidget(decorate(host.cancellable,'stop'))
        self.status=self.strip
        col.addWidget(self.strip);col.addWidget(host.bar)
        self.tools,tools=box(False,(12,0,12,0),4,'editTools');self.tools.setFixedHeight(56)
        tools.addWidget(decorate(host.fit,'zoom'))
        host.compare.setText('원본 보기');host.compare.setToolTip('누르고 있는 동안 원본을 표시합니다.')
        tools.addWidget(decorate(host.compare,'original'))
        tools.addWidget(decorate(host.side,'compare'))
        tools.addStretch()
        self.draft=button('API 결과 검토',host.reviewApi,'review')
        self.draft.setToolTip('현재 이미지의 마지막 유료 응답을 다시 엽니다. 추가 요청이나 요금이 없습니다.')
        tools.addWidget(self.draft)
        self.paid=button('API 합성',host.paidEdit,'layers')
        self.paid.setToolTip('OpenAI 유료 이미지 편집 · 전송 전 비용 확인')
        tools.addWidget(self.paid)
        self.review=button('문구 검토',self.reviewMenu,'review');tools.addWidget(self.review)
        tools.addWidget(separator());tools.addWidget(decorate(host.copy,'copy'))
        tools.addWidget(decorate(host.save,'save','fill'))
        host.clear.setToolTip('현재 이미지 비우기');host.clear.setAccessibleName('현재 이미지 비우기');host.clear.setText('')
        tools.addWidget(decorate(host.clear,'close'));col.addWidget(self.tools)
        host.translate.setText('번역 보기');service.addWidget(decorate(host.translate,'play','fill'))
        self.drawer,side=box(True,(19,18,18,16),10,'drawer')
        self.drawer.setFixedWidth(246)
        bodyrow.addWidget(self.drawer);self.drawer.hide()
        head,h=box();h.addWidget(text('세부 옵션','drawerTitle'));h.addStretch()
        close=button('',lambda:self.advanced.setChecked(False),'close');close.setAccessibleName('세부 옵션 닫기')
        h.addWidget(close);side.addWidget(head)
        side.addWidget(text('글자 인식','category'))
        host.hand.setText('일본어 손글씨');side.addWidget(host.hand)
        side.addSpacing(5);side.addWidget(text('로고 처리','category'))
        host.logoBox.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
        for i,title in enumerate(['이미지에 번역','하단에 표시','원본 유지']):host.logoBox.setItemText(i,title)
        side.addWidget(host.logoBox)
        side.addWidget(text('한글 글꼴','category'));side.addWidget(host.typeBtn)
        side.addSpacing(5);side.addWidget(text('캡처 결과','category'));side.addWidget(host.inplace)
        side.addStretch()
        foot,f=box(False,(14,0,16,0),7,'dock');foot.setFixedHeight(56);root.addWidget(foot)
        self.options=[]
        for model,title,glyph in [(host.lang,'원문 언어','world'),(host.provider,'번역 엔진','pc'),(host.styleBox,'합성 방식','layers')]:
            control=BarButton();decorate(control,glyph,'selection')
            control.setAccessibleName(title);control.setToolTip(title+' 선택')
            control.clicked.connect(lambda _,b=control,c=model:self.pick(b,c))
            model.currentIndexChanged.connect(self.refreshChoices)
            self.options.append((model,control));f.addWidget(control)
            if model!=host.styleBox:f.addWidget(separator())
        f.addStretch()
        self.advanced=button('세부 옵션',lambda:None,'options');self.advanced.setCheckable(True)
        self.advanced.toggled.connect(self.drawer.setVisible)
        self.advanced.toggled.connect(self.compact)
        f.addWidget(self.advanced)
        self.refreshModels()
        self.refreshChoices()
        host.pasteBtn.setToolTip('붙여넣기   Ctrl + V')
        host.openBtn.setToolTip('파일 열기   Ctrl + O')
        host.copy.setToolTip('결과 복사   Ctrl + C')
        host.save.setToolTip('PNG 저장   Ctrl + S')
        self.review.setToolTip('문구 선택 및 다시 읽기')
        self.update()

    def __init__(self,host):
        self.host=host

    def refreshModels(self):
        import model_store
        self.missing={m:bool(model_store.inventory(m)[0]) for m in model_store.PACKS}
        self.updateModels()

    def updateModels(self):
        h=self.host
        needs=self.missing[h.modelMode()] or (h.styleBox.currentIndex()==2 and self.missing['restore'])
        self.setup.setVisible(not h.wholeApi() and needs)
        self.models.setText('PC 모델 설치' if needs and not h.wholeApi() else 'PC 모델')
        self.models.setEnabled(not h.busy and not h.loop)
        self.models.setToolTip('PC 번역 모델 설치, 파일 확인, 이전 버전에서 가져오기')
        self.guide.setVisible(h.settings.value('homeGuide','1')=='1')
        if h.wholeApi():
            desc='이미지를 열면 전송할 원본과 예상 비용을 먼저 확인합니다.'
        elif not h.nllbEnabled() and h.provider.currentIndex()==2:
            desc='경량 번역이 꺼져 있습니다. PC 정밀 또는 API를 선택하거나 설정에서 NLLB를 켜세요.'
        elif needs:
            desc='PC 번역을 처음 사용한다면 아래에서 모델을 설치하세요.'
        else:
            desc='읽을 부분을 캡처하거나 이미지 파일을 여기로 끌어오세요.'
        self.lede.setText(desc)

    def showGuide(self):
        from PySide6.QtWidgets import QCheckBox
        h=self.host
        d=QDialog(h);d.setWindowTitle('처음 사용 안내')
        col=QVBoxLayout(d);col.setSpacing(11);col.setContentsMargins(24,20,24,20)
        col.addWidget(text('이미지에서 번역문 읽기','brandName'))
        for title,body in [
            ('1   번역 방식 선택','PC 모델에서 경량 또는 정밀을 설치하고 이 방식 사용을 누르세요.\n경량은 빠른 표시, 정밀은 만화와 포스터의 배치에 적합합니다.'),
            ('2   이미지 열기','영역 캡처로 읽을 부분을 지정하거나 파일을 끌어오세요.\n일본어 만화는 하단에서 일본어와 정밀, 맞춤 합성을 선택하세요.'),
            ('3   원문 확인과 저장','좌우 비교로 원문과 대조하고 문구 검토에서 수정할 수 있습니다.\n작은 글자나 로고는 누락될 수 있습니다. 결과는 PNG로 저장하세요.'),
            ('전체 API 사용 시','설정에서 API 키와 모델을 선택하세요. PC 모델은 선택 사항입니다.\n이미지가 외부로 전송되며 승인한 요청에 사용료가 발생합니다.')]:
            col.addWidget(text(title,'drawerTitle'));col.addWidget(text(body,'lede'))
        show=QCheckBox('첫 화면에 이 안내 버튼 표시')
        show.setChecked(h.settings.value('homeGuide','1')=='1')
        col.addWidget(show)
        end,line=box(space=6);line.addStretch()
        line.addWidget(button('확인',d.accept,'book','primary'));col.addWidget(end)
        if d.exec():
            h.settings.setValue('homeGuide','1' if show.isChecked() else '0')
            self.updateModels()
        d.deleteLater()

    def refreshChoices(self,*_):
        h=self.host
        for model,b in self.options:
            value=model.currentText()
            if model==h.lang:value=('자동 감지' if model.currentIndex()==0 else value)+'  →  한국어'
            if model==h.provider:
                paid=model.currentIndex()==1 or h.wholeApi()
                if h.wholeApi():value='OpenAI 이미지'
                b.setIcon(icon('cloud' if paid else 'pc','#bf652d' if paid else TEAL))
                if paid:value+=' / 유료'
            if model==h.styleBox:
                b.setIcon(icon('cloud' if h.paidStyle() else 'layers','#bf652d' if h.paidStyle() else TEAL))
                b.setToolTip(STYLE_HELP[model.currentIndex()])
            b.setText(value.replace(' · ',' / ').replace('·',' 및 '))
        if hasattr(self,'advanced'):
            self.advanced.setText('손글씨 · 세부 옵션' if h.hand.isChecked() else '세부 옵션' + (' •' if h.logoBox.currentIndex() or h.family else ''))

    def menu(self,b,items):
        m=QMenu(self.host);m.setMinimumWidth(192)
        for key,title,fn,on,checked in items:
            if key is None:m.addSeparator();continue
            a=m.addAction(title);a.setEnabled(on)
            if checked is not None:a.setCheckable(True);a.setChecked(checked)
            elif key:a.setIcon(icon(key))
            a.triggered.connect(lambda clicked=False,action=fn:QTimer.singleShot(0,action))
        self.showMenu(b,m)

    def showMenu(self,b,m):
        above=b.mapTo(self.host,QPoint()).y()>self.host.height()//2
        offset=min(0,self.host.width()-b.mapTo(self.host,QPoint()).x()-m.sizeHint().width()-12)
        m.exec(b.mapToGlobal(QPoint(offset,-m.sizeHint().height()-5 if above else b.height()+5)))
        m.deleteLater()

    def pick(self,b,c):
        if c==self.host.styleBox:
            return self.showMenu(b,self.styleMenu())
        items=[('',('자동 감지' if c==self.host.lang and i==0 else c.itemText(i)),lambda n=i:c.setCurrentIndex(n),True,c.currentIndex()==i) for i in range(c.count())]
        self.menu(b,items)

    def styleMenu(self):
        h=self.host
        c=h.styleBox
        menu=QMenu(h)
        menu.setMinimumWidth(192)
        def add(parent,i,title=None):
            a=parent.addAction(title or c.itemText(i))
            a.setData(i)
            a.setCheckable(True)
            a.setChecked(c.currentIndex()==i)
            a.setToolTip(STYLE_HELP[i])
            a.triggered.connect(lambda checked=False:QTimer.singleShot(0,lambda:c.setCurrentIndex(i)))
        def group(title,indices):
            sub=menu.addMenu(title)
            sub.setToolTipsVisible(True)
            if c.currentIndex() in indices:
                sub.menuAction().setCheckable(True)
                sub.menuAction().setChecked(True)
            return sub
        menu.setToolTipsVisible(True)
        add(menu,0)
        add(menu,1)
        extra=group('기타 PC 합성',(2,3))
        add(extra,2)
        add(extra,3,'반투명 자막 (복잡한 배경)')
        menu.addSeparator()
        paid=group('유료 API',(4,5))
        add(paid,4,'번역문 합성')
        add(paid,5,'전체 번역 및 합성')
        return menu

    def settingsMenu(self):
        import screen_paths
        h=self.host
        self.menu(self.cfg,[
            ('book','처음 사용 안내',self.showGuide,True,None),
            ('pc','PC 모델 설치 및 관리',h.manageModels,not h.busy and not h.loop,None),
            ('options','비영리 모델 사용 설정',self.modelPolicy,not h.busy and not h.loop,None),
            ('folder','설치 및 데이터 위치',lambda:screen_paths.show_locations(h),True,None),
            ('book','사용자 사전 및 설정',h.prefBtn.click,h.prefBtn.isEnabled(),None),
            ('pc','내 PC 사양과 권장 사양',h.showSpecs,not h.busy,None),
            (None,)*5,
            ('key','API 키 및 모델',h.conf.click,h.conf.isEnabled(),None),
            ('cost','API 사용량 및 비용',h.costBtn.click,h.costBtn.isEnabled(),None),
            (None,)*5,
            ('info','스크린닷 정보',self.about,True,None)])

    def modelPolicy(self):
        from PySide6.QtWidgets import QCheckBox, QMessageBox
        h=self.host
        if h.busy or h.loop:return
        d=QDialog(h);d.setWindowTitle('비영리 모델 사용 설정')
        layout=QVBoxLayout(d);layout.setContentsMargins(22,20,22,18);layout.setSpacing(14)
        enabled=QCheckBox('NLLB 번역 및 누락 보완 허용 (비영리 목적 전용)')
        enabled.setChecked(h.nllbEnabled())
        layout.addWidget(enabled)
        layout.addWidget(QLabel('켬　PC 경량 번역과 정밀 및 API 번역의 누락 보완에 사용합니다.\n'
            '끔　PC 정밀은 Qwen만 사용합니다. 문자 인식과 API는 계속 쓸 수 있습니다.\n'
            '　　 경량 번역을 쓸 수 없으며 번역되지 않는 문구가 늘 수 있습니다.\n\n'
            '이미 받은 모델은 삭제하지 않습니다. 자동 결제나 이미지 전송은 없습니다.\n'
            '사용 목적에 맞는 원본 이미지 권한과 각 모델의 이용 조건을 확인하세요.'))
        link=QLabel('<a href="https://creativecommons.org/licenses/by-nc/4.0/deed.ko">NLLB 사용 조건 확인</a>')
        link.setOpenExternalLinks(True);layout.addWidget(link)
        actions=QHBoxLayout();actions.addStretch()
        actions.addWidget(button('취소',d.reject,'close'))
        actions.addWidget(button('적용',d.accept,'save','primary'))
        layout.addLayout(actions)
        try:
            if not d.exec() or enabled.isChecked()==h.nllbEnabled() or h.busy or h.loop:return
            if h.pic is not None:
                QMessageBox.information(h,'기존 결과 유지','이전 번역문이 재사용되지 않도록 결과를 저장하고 이미지를 닫은 뒤 변경하세요.')
                return
            h.settings.setValue('allowNllb','1' if enabled.isChecked() else '0')
            h.memo.clear();h.cache.clear();h.prior=None
            if not enabled.isChecked():
                import vision
                vision._translator.cache_clear()
            self.refreshModels()
            h.note.setText('비영리 NLLB 사용 '+('켬' if h.nllbEnabled() else '끔'))
        finally:d.deleteLater()

    def about(self):
        d=QDialog(self.host);d.setWindowTitle('스크린닷 정보')
        layout=QVBoxLayout(d);layout.setContentsMargins(24,22,24,20);layout.setSpacing(16)
        header,line=box(space=8)
        mark=QLabel();mark.setPixmap(brand());line.addWidget(mark)
        line.addWidget(text('스크린닷','brandName'));line.addStretch()
        line.addWidget(text(QApplication.applicationVersion()+' 개발판','muted'))
        layout.addWidget(header)
        layout.addWidget(text('캡처한 화면과 이미지 속 글자를 한국어로 번역합니다.','lede'))
        credits,line=box(space=12)
        line.addWidget(text('제작','muted'));line.addWidget(text(STUDIO,'drawerTitle'));line.addStretch()
        layout.addWidget(credits)
        layout.addWidget(QLabel('Qt, PySide6, Shiboken 6.8.3  /  LGPL v3\n'
            '호환 라이브러리로 교체하고 수정 내용을 디버깅할 수 있습니다.\n'
            'Noto Sans KR  /  SIL Open Font License 1.1'))
        import screen_paths
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        folder=screen_paths.APP/('' if screen_paths.INSTALLED else '..')/'licenses'
        location=folder.resolve() if folder.is_dir() else screen_paths.APP/'MODEL_NOTICES.md'
        layout.addWidget(button('이용 안내 및 라이선스 열기',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(location))),'folder'))
        close=QPushButton('닫기');close.setObjectName('primary');close.clicked.connect(d.accept)
        layout.addWidget(close,0,Qt.AlignRight)
        d.exec()
        d.deleteLater()

    def reviewMenu(self):
        h=self.host
        self.menu(self.review,[('review','문구 선택',h.phraseBtn.click,h.phraseBtn.isEnabled(),None),
                               ('repeat','다시 읽기',h.reviewBtn.click,h.reviewBtn.isEnabled(),None),
                               ('play','현재 설정으로 번역 보기',h.translate.click,h.translate.isEnabled(),None)])

    def compact(self,*_):
        h=self.host
        self.image.setVisible(h.height()>=620)
        small=h.width()<970
        tight=h.width()-(246 if self.advanced.isChecked() else 0)<775
        for b,name,hide in [(h.pasteBtn,'붙여넣기',small),(h.openBtn,'파일 열기',small),
                            (h.copy,'결과 복사',tight),(h.compare,'원본 보기',tight)]:
            b.setAccessibleName(name)
            b.setText('' if hide else name)
        if tight:
            h.compare.setToolTip('원본 보기 · 누르고 있는 동안 표시')
        else:h.compare.setToolTip('누르고 있는 동안 원본을 표시합니다.')

    def update(self):
        h=self.host
        has=h.pic is not None
        result=h.result is not None
        area=h.lastArea is not None
        self.stage.setCurrentIndex(int(has))
        self.whole.setChecked(h.wholeApi())
        self.whole.setText('전체 API 사용 중 / 해제' if h.wholeApi() else '전체 API 사용 / 유료')
        self.updateModels()
        self.inputs.setVisible(has)
        self.strip.setVisible(has or bool(h.note.text()))
        self.tools.setVisible(has and not h.busy)
        h.translate.setVisible(has and not h.busy and not result and not h.loop)
        self.cfg.setEnabled(h.prefBtn.isEnabled())
        self.draft.setVisible(has and h.apiDraft is not None and not h.busy and not h.loop
                              and h.apiDraft.context==h.apiContext())
        self.paid.setText('전체 API 재요청' if h.wholeApi() else 'API 합성')
        self.paid.setVisible((result and h.wholeApi()) or bool(h.editSource()))
        self.review.setEnabled(h.phraseBtn.isEnabled() or h.reviewBtn.isEnabled())
        self.review.setText('문구 검토' + (' •' if result and (h.checkNeeded or h.unplaced) else ''))
        h.compare.setVisible(result);h.side.setVisible(result);h.copy.setVisible(result);h.save.setVisible(result)
        self.review.setVisible(h.phraseBtn.isEnabled() or h.reviewBtn.isEnabled())
        for w in (self.repeatRule,h.repeatBtn,h.autoBtn):w.setVisible(area)
        h.repeatBtn.setVisible(area and not h.loop)
        h.autoBtn.setIcon(icon('stop','#b13339') if h.loop else icon('play',TEAL))
        if bool(h.autoBtn.property('active'))!=h.loop:
            h.autoBtn.setProperty('active',h.loop)
            h.autoBtn.style().unpolish(h.autoBtn);h.autoBtn.style().polish(h.autoBtn)
        for model,b in self.options:b.setEnabled(model.isEnabled())
        h.typeBtn.setText(h.typeBtn.fontMetrics().elidedText(h.family or '자동 선택',Qt.ElideRight,162))
        self.refreshChoices()
        self.compact()
        if has and not h.zoom:QTimer.singleShot(0,h.display)

