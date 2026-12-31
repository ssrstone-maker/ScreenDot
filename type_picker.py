"""A searchable-by-keyboard catalog. Render previews with the same faces as export."""
from PIL import Image, ImageDraw
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QVBoxLayout, QComboBox, QCheckBox
import lettering

def pick(owner,current,button,label,row,pix):
    fonts=lettering.catalog()
    dialog=QDialog(owner)
    dialog.setWindowTitle('글꼴 선택')
    dialog.setMinimumWidth(486)
    pane=QVBoxLayout(dialog)
    pane.setContentsMargins(23,21,23,20)
    pane.setSpacing(13)
    pane.addWidget(label('한글 글꼴','logo'))
    pane.addWidget(label('자동은 글자마다 원본의 획과 굵기를 살핍니다. 직접 고르면 전체에 적용합니다.','muted'))
    auto=QCheckBox('원본에 맞춰 자동 선택')
    auto.setChecked(current not in fonts)
    pane.addWidget(auto)
    groups,choices=QComboBox(),QComboBox()
    groups.addItem('전체',None)
    for category,name in lettering.GROUPS.items():
        groups.addItem(name,category)
    choices.setMinimumWidth(300)
    choices.setMaxVisibleItems(12)
    pane.addLayout(row(groups,choices))
    preview=label('')
    preview.setAlignment(Qt.AlignCenter)
    pane.addWidget(preview)
    info=label('','muted')
    pane.addWidget(info)
    pane.addWidget(label('선택한 글꼴에 없는 한글은 해당 줄에 대체 글꼴을 사용합니다.','muted'))
    example='햇살 좋은 어느 날'
    def refresh():
        enabled=not auto.isChecked()
        groups.setEnabled(enabled)
        choices.setEnabled(enabled)
        family=choices.currentData() if enabled else lettering.SANS
        if not family:return
        image=Image.new('RGB',(462,126),'white')
        pen=ImageDraw.Draw(image)
        for y,size,weight,s in [(42,38,700,example),(91,21,400,'지금, 여기에서  0123456789')]:
            spec=lettering.choose(family,weight,s)
            face=lettering.face(size,spec)
            l,t,r,b=face.getbbox(s)
            pen.text(((462-r-l)/2,y-(b+t)/2),s,font=face,fill='#173c3a')
        preview.setPixmap(pix(image))
        msg='자동 선택 예시' if not enabled else family+'  ·  '+lettering.GROUPS[fonts[family][0]['category']]
        info.setText(msg+f'     /     글꼴 {len(fonts)}종 포함')
    def populate():
        choices.blockSignals(True)
        choices.clear()
        for name in sorted(fonts,key=str.casefold):
            if groups.currentData() in (None,fonts[name][0]['category']):
                choices.addItem(name,name)
        idx=choices.findData(current or lettering.SANS)
        if idx>=0:choices.setCurrentIndex(idx)
        choices.blockSignals(False)
        refresh()
    auto.toggled.connect(refresh)
    groups.currentIndexChanged.connect(populate)
    choices.currentIndexChanged.connect(refresh)
    populate()
    pane.addLayout(row(button('자동으로 복원',lambda:auto.setChecked(True)),None,
                       button('취소',dialog.reject),button('적용',dialog.accept,'primary')))
    if dialog.exec()!=QDialog.Accepted:return current
    return '' if auto.isChecked() else choices.currentData() or ''

