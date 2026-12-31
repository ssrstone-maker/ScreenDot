"""Choose which recognized phrases to translate for the current picture."""
from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
)


class _Phrases(QTreeWidget):
    """Space toggles the current row even when focus is in a text column."""

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            item = self.currentItem()
            if item and not item.isDisabled() and not event.isAutoRepeat():
                _toggle(item)
            event.accept()
            return
        super().keyPressEvent(event)


def _toggle(item):
    state = Qt.Unchecked if item.checkState(0) == Qt.Checked else Qt.Checked
    item.setCheckState(0, state)


def _button(text, handler):
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.setCursor(Qt.PointingHandCursor)
    button.clicked.connect(handler)
    return button


def pick(parent, rows, translations, excluded, logo_mode):
    """Return excluded indices or None on cancel. Keep locked choices intact."""
    prior = set(excluded or ())
    dialog = QDialog(parent)
    dialog.setWindowTitle('번역할 문구 선택')
    dialog.resize(740, 315 + min(8, len(rows)) * 36)
    pane = QVBoxLayout(dialog)
    pane.setContentsMargins(22, 20, 22, 18)
    pane.setSpacing(11)

    heading = QHBoxLayout()
    title = QLabel('번역할 문구')
    title.setObjectName('logo')
    heading.addWidget(title)
    heading.addStretch()
    count = QLabel()
    count.setStyleSheet('color:#076555;font-weight:600;')
    heading.addWidget(count)
    pane.addLayout(heading)
    pane.addWidget(QLabel('체크한 문구만 번역합니다. 해제한 부분은 원본 그대로 남습니다.'))

    tree = _Phrases()
    tree.setAccessibleName('번역할 문구 목록')
    tree.setHeaderLabels(['번역 대상', '원문', '기존 번역'])
    tree.setRootIsDecorated(False)
    tree.setItemsExpandable(False)
    tree.setSelectionMode(QAbstractItemView.SingleSelection)
    tree.setUniformRowHeights(True)
    tree.setMinimumSize(470, 125)
    tree.header().setStretchLastSection(False)
    tree.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
    for column in (1, 2):
        tree.header().setSectionResizeMode(column, QHeaderView.Stretch)
    tree.setStyleSheet('''
        QTreeWidget {background:white;border:1px solid #d7e3e8;border-radius:8px;outline:0;}
        QTreeWidget::item {padding:8px 6px;border-bottom:1px solid #eef2f5;}
        QTreeWidget::item:hover {background:#f0faf7;}
        QTreeWidget::item:selected {background:#e0f4ee;color:#076555;}
        QTreeWidget::item:disabled {background:#f4f6f8;color:#738194;}
        QHeaderView::section {background:#edf4f5;border:0;padding:9px 7px;font-weight:600;}
    ''')
    pane.addWidget(tree, 1)

    names = {'prefix': '로고 윗글', 'title': '로고 제목', 'subtitle': '로고 부제'}
    enabled = {}
    for i, (box, source, _) in enumerate(rows):
        logo = getattr(box, 'caption', False)
        locked = logo and logo_mode == 2
        kind = names.get(getattr(box, 'kind', ''), '로고') if logo else '문구'
        if logo and getattr(box.logo,'uncertain',False):kind+=' 후보'
        cached = translations[i] if translations and i < len(translations) else None
        item = QTreeWidgetItem(tree, [f'{i+1:02}   {kind}', source, cached or '—'])
        for col, value in ((1, source), (2, cached)):
            if value:
                item.setToolTip(col, '<p>' + escape(value) + '</p>')
        item.setCheckState(0, Qt.Unchecked if locked or i in prior else Qt.Checked)
        if locked:
            item.setDisabled(True)
        else:
            enabled[i] = item
    if len(enabled) < len(rows):
        help_text = QLabel('로고 번역이 꺼져 있습니다. 로고를 선택하려면 세부 옵션에서 로고 처리를 바꾸세요.')
        help_text.setObjectName('muted')
        help_text.setWordWrap(True)
        pane.addWidget(help_text)

    def update_count():
        checked = sum(it.checkState(0) == Qt.Checked for it in enabled.values())
        count.setText(f'{checked} / {len(enabled)}개 선택')

    def mark_all(state):
        tree.blockSignals(True)
        for item in enabled.values():
            item.setCheckState(0, state)
        tree.blockSignals(False)
        update_count()

    # A click directly on the native indicator already changes the state.
    # A click anywhere else in the row should toggle the same item once.
    pressed = {}
    def remember(item, column):
        pressed['state'] = item.checkState(0)

    def clicked(item, column):
        if not item.isDisabled() and item.checkState(0) == pressed.pop('state', None):
            _toggle(item)

    tree.itemPressed.connect(remember)
    tree.itemClicked.connect(clicked)
    tree.itemChanged.connect(update_count)
    update_count()
    if enabled:
        tree.setCurrentItem(next(iter(enabled.values())))
        tree.setFocus()
    hint = QLabel('행 클릭 또는 스페이스로 선택 · 기존 번역은 다시 사용합니다.')
    hint.setObjectName('muted')
    pane.addWidget(hint)
    footer = QHBoxLayout()
    for text, state in [('전체 선택', Qt.Checked), ('전체 해제', Qt.Unchecked)]:
        button = _button(text, lambda checked=False, s=state: mark_all(s))
        button.setEnabled(bool(enabled))
        footer.addWidget(button)
    footer.addStretch()
    footer.addWidget(_button('취소', dialog.reject))
    apply = _button('적용', dialog.accept)
    apply.setObjectName('primary')
    apply.setDefault(True)
    footer.addWidget(apply)
    pane.addLayout(footer)
    try:
        if dialog.exec() != QDialog.Accepted:
            return None
        result = prior.difference(enabled)
        result.update(i for i, it in enabled.items() if it.checkState(0) != Qt.Checked)
        return result
    finally:
        dialog.deleteLater()
