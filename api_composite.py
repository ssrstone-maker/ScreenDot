"""One paid edit of a whole image or selected translations. Preview before sending."""
import api_typeset as typeset
from PySide6.QtWidgets import QTableWidget,QTableWidgetItem,QHeaderView
from PySide6.QtCore import Qt,QThread
from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QComboBox,QPlainTextEdit,QMessageBox
from dot_controls import button,line
import api_meter as meter
import re

def reading_warning(a,scale):
    if a.get('warnings') or a.get('proof'):
        return ' / '.join(a.get('warnings',[])+a.get('proof',[]))
    value=a['source']+' '+a['ko']
    if re.search(r'\[\s*(?:\.{3,}|…+|\?+|[Uu]nreadable|[Ii]llegible)\s*\]|판독\s*불가|�',value):
        return '판독 불분명 / 원문 대조 필요'
    x,y,r,b=a['box']
    if not typeset.preserve(a) and scale*min(r-x,b-y)<9:
        return '작은 글자 / 가독성 확인'
    return ''

def plan(pic,rows,tr,mode,excluded):
    import row_delivery
    w,h=pic.size
    work=[];protect=[];targets={};strings={}
    for i,(box,source,_) in enumerate(rows):
        target=tr[i]
        l,t,r,b=map(int,box)
        q=max(0,l),max(0,t),min(w,r),min(h,b)
        if q[0]>=q[2] or q[1]>=q[3]:continue
        if i in excluded or (mode and getattr(box,'caption',False)) or not target or source==target or isinstance(target,row_delivery.Pending):
            protect.append(q)
            continue
        coords=[round(z*1000/(w if j%2==0 else h)) for j,z in enumerate(q)]
        work.append([i,coords,source,str(target)])
        targets[i]=q;strings[i]=(source,str(target))
    if not work:raise ValueError('원위치에 합성할 번역문이 없습니다. 문구 선택과 번역 결과를 확인하세요.')
    return dict(size=pic.size,whole=False,targets=targets,protect=protect,work=work,strings=strings)

class Inventory(QThread):
    def run(self):
        import page_inventory
        self.lines=[]
        self.failed=False
        try:
            import vision
            with vision.ocr_session(self.memo):
                self.lines=page_inventory.scan(self.pic,self.language,self.isInterruptionRequested)
        except Exception:self.failed=True


def preflight(host,pic,memo=None):
    import vision
    if not (vision.OCR/'ch_PP-OCRv4_det_infer.onnx').exists():return [],'PC 판독 미설치'
    from PySide6.QtWidgets import QProgressDialog
    from PySide6.QtCore import QEventLoop
    d=QProgressDialog('PC에서 원본과 확대 구역을 판독하고 있습니다. 아직 전송하지 않았습니다.','요청 취소',0,0,host)
    d.setWindowTitle('원본 문자 대조')
    d.setWindowModality(Qt.ApplicationModal)
    d.setMinimumDuration(0)
    loop=QEventLoop()
    worker=Inventory(d)
    worker.memo=memo
    worker.pic=pic
    worker.language=host.lang.currentText()
    d.canceled.connect(worker.requestInterruption)
    worker.finished.connect(loop.quit)
    d.show()
    worker.start()
    try:loop.exec()
    finally:
        worker.requestInterruption()
        worker.wait()
        cancelled=d.wasCanceled()
        d.close()
        d.deleteLater()
    if cancelled:return None,''
    return worker.lines,('사전 대조 실패' if worker.failed else f'PC 판독 후보 {len(worker.lines)}개')


def _prepare_source(pic,language,memo,cancel):
    # Independent CPU work only. Do not use the API response, the key, or
    # any paid fallback. The caller owns this job's cache until we join.
    import vision,source_map
    with vision.ocr_session(memo):
        lines=source_map.detect(pic,language,cancel)
        if language in ('일본어','자동') and not cancel():
            import print_gaps
            if print_gaps.available(pic):
                for _ in print_gaps.slices(pic,cancel):
                    if cancel():break
                if not cancel():print_gaps.pm.detect(pic,vertical_boxes=True)
        return lines


class Edit(QThread):
    def run(self):
        self.result=None;self.error=''
        memo=getattr(self,'memo',None)
        if memo is None:memo={}
        try:
            import vision
            token=vision.allow_nllb.set(getattr(self,'nllb',True))
            try:
                with vision.ocr_session(memo):
                    self._process(memo)
            finally:
                vision.allow_nllb.reset(token)
        except ValueError as exc:self.error=str(exc)
        except Exception:self.error='합성 처리 오류 · API 사용 기록을 확인하세요.'
        finally:
            self.key=''
            memo.clear()

    def _process(self,memo):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        body=typeset.payload(self.pic,*self.request)
        if self.isInterruptionRequested():return
        source_lines=None
        stop=Event()
        def cancelled():
            return stop.is_set() or self.isInterruptionRequested()
        with ThreadPoolExecutor(max_workers=1) as pool:
            task=None
            if self.whole and self.plan.get('inventory'):
                try:task=pool.submit(_prepare_source,self.pic,self.language,memo,cancelled)
                except RuntimeError:pass
            try:
                self.regions,self.receipt=meter.post(self.key,body,self.expected,lambda data:typeset.parse(data,self.plan),
                                                    self.prices,whole=self.whole,vision=('%dx%d'%self.request[1],self.request[2]))
            except (meter.ImageOutputLimit,meter.ImageConnectionLost) as exc:
                if not self.whole:raise
                self.regions,self.receipt=[],exc.receipt
            except BaseException:
                stop.set()
                raise
            if task is not None:
                try:source_lines=task.result()
                except Exception:pass  # relocate() will run the ordinary detector
        empty=self.whole and not self.regions
        if self.isInterruptionRequested():return
        try:
            self.audit=typeset.audit(self.pic,self.regions,self.whole,self.language,self.isInterruptionRequested,self.plan.get('inventory',[]))
        except Exception:
            self.audit='PC 추가 대조 실패'
        import page_inventory
        if empty:
            self.audit=self.receipt['status']+' / '+self.audit+' / API 재요청 없음'
            if self.regions:self.audit+=' / PC 단독 복구본, 누락 확인 필요'
        elif self.whole and self.receipt['status']!='응답 완료':
            self.audit=self.receipt['status']+' / 누락 확인 필요 / '+self.audit
        if self.receipt.get('skipped'):
            self.audit+=f" / API 영역 제외 {self.receipt['skipped']}건"
        if not self.regions:
            raise ValueError('API가 문구를 반환하지 않았습니다. '+self.audit+' / 사용 기록을 확인하세요.')
        if self.isInterruptionRequested():return
        if self.whole:
            import source_map
            try:
                self.regions=source_map.relocate(self.pic,self.regions,self.language,
                    self.isInterruptionRequested,strict=False,lines=source_lines,inventory=self.plan.get('inventory',[]))
                count=len(self.regions)
                self.regions=typeset.reconcile_relocated(self.regions)
                if len(self.regions)<count:self.audit+=f' / 중복 줄 정리 {count-len(self.regions)}건'
                found=sum(bool(a.get('reidentified')) for a in self.regions)
                self.audit+=f' / 원본 위치 대조 {found}건'
            except Exception:
                self.audit+=' / 원본 재검출 실패, 이번 응답 위치 사용'
        if self.isInterruptionRequested():return
        import layout_contract,quality
        for a in self.regions:
            if self.whole:
                terms=getattr(self,'terms',{})
                exact=terms.get(quality.norm(a['source'].strip()))
                if exact and exact!=a['ko']:a.update(prior=a['ko'],ko=exact,local='사용자 사전 적용')
                layout_contract.verify(a,terms)
                if a.get('role')=='logo' and self.plan.get('logo'):
                    a['keep_logo']=True
                    if self.plan['logo']==2:a['ko']=a['source']
            if not typeset.color(a['ink']) and not a.get('unlocated'):
                a['ink']=typeset.sample_ink(self.pic,a['box']) or '#202020'
                layout_contract.flag(a,'글자색 재측정')
        self.pending=page_inventory.review_remaining(self.plan.get('inventory',[]),self.regions)
        if self.pending:self.audit+=f' / 판독 대조 필요 {len(self.pending)}건'
        scale=typeset.print_scale(self.pic,self.regions) if self.whole else 1
        self.result,self.issues=typeset.compose(self.pic,self.regions,self.plan['protect'],scale=scale,
            on_background=lambda bg:setattr(self,'background',bg))
        if self.plan.get('inventory'):
            self.receipt['local_candidates']=len(self.plan['inventory'])
            self.receipt['unresolved_candidates']=len(self.pending)
        if meter.record_layout(self.receipt,self.regions,self.issues) is False:
            self.audit+=' / 배치 기록 저장 실패'

IMAGE_SELECTION='imageApiSelection'

def last_selection(settings):
    # Keep image requests independent from the text-only API model.
    saved=settings.value(IMAGE_SELECTION,'')
    if isinstance(saved,str):
        model,sep,level=saved.partition('/')
        if sep and model in typeset.MODELS:
            effort=level or None
            return model,effort if effort in typeset.efforts(model) else None
    return typeset.DEFAULT_MODEL,None

def start(host,source=None,*,whole=False,model=None,effort=None):
    if host.busy or host.loop or host.pic is None:return
    automatic=whole or source is not None
    if not whole:
        source=source or host.editSource()
        if not source:return
    pic=host.pic
    try:
        p=dict(size=pic.size,whole=True,protect=[],work=None,targets={}) if whole else plan(pic,source[0],source[1],*source[2])
        scan_note=''
        memo={}
        if whole:
            p['inventory'],scan_note=preflight(host,pic,memo)
            if p['inventory'] is None or host.pic is not pic:return host.note.setText('전송 전 취소')
        d=QDialog(host);d.setWindowTitle('유료 API 전체 번역 및 합성' if whole else '유료 API 합성 (한 장)');v=QVBoxLayout(d)
        size='%dx%d'%p['size']
        caption=QLabel(f"OpenAI   /   원본 {size}   /   "+(f"{host.lang.currentText()} → 한국어" if whole else f"{len(p['work'])}개 영역"))
        caption.setObjectName('drawerTitle');v.addWidget(caption)
        if whole:
            p['logo']=host.logoBox.currentIndex()
            import model_store
            if not host.nllbEnabled():
                support='NLLB 사용 안 함. 가능한 경우 PC 정밀로 누락을 보완합니다.'
            elif model_store.inventory('light')[0]:
                support='NLLB 보완 준비 안 됨. 필요하면 PC 모델에서 경량을 설치하세요.'
            else:
                support='비영리 NLLB와 사용 가능한 정밀 모델로 누락을 보완할 수 있습니다.'
            v.addWidget(QLabel('이미지 전체를 보내 번역문과 배치 정보를 받습니다. PC에서 원본 해상도로 글자를 그립니다.\n'
                '사전은 PC에서 대조합니다. 로고 표시는 설정을 따릅니다. 제외 영역도 이미지에 포함됩니다.\n'
                +support+' 추가 API 호출은 없습니다.'))
        else:v.addWidget(QLabel('제외한 영역도 보이는 이미지 전체와 아래 원문, 번역문, 위치를 전송합니다.\n'
            'API가 정한 색과 스타일로 선택한 번역문을 PC에서 원본에 그립니다.'))
        preview=QLabel();preview.setAlignment(Qt.AlignCenter)
        preview.setPixmap(host.original.scaled(560,180,Qt.KeepAspectRatio,Qt.SmoothTransformation));v.addWidget(preview)
        if not whole:
            lines=QPlainTextEdit();lines.setReadOnly(True);lines.setPlainText('\n'.join(f'{a} → {b}   {q}' for _,q,a,b in p['work']))
            v.addWidget(lines)
        inventory_label=QLabel()
        if whole:v.addWidget(inventory_label)
        if model is None:
            model,effort=last_selection(host.settings)
        models=QComboBox();strength=QComboBox()
        for code,(name,_,_) in typeset.MODELS.items():
            models.addItem(f'{name}  /  {code}',code)
        models.setCurrentIndex(models.findData(model))
        models.setAccessibleName('이미지 추론 모델')
        strength.setAccessibleName('추론 강도')
        v.addLayout(line(QLabel('모델'),models,None,QLabel('추론 강도'),strength))
        fee=QLabel();fee.setStyleSheet('background:white; padding:9px; border:1px solid #d7e1e6; border-radius:7px;')
        v.addWidget(fee)
        hint=QLabel('기본 예상에는 추가 추론 비용이 빠져 있습니다. 추론만으로 출력 한도를 다 쓰면 결과 없이도 과금됩니다.\n'
                    '실제 비용은 다를 수 있습니다. 높은 강도에서는 출력 한도 기준 비용도 확인하세요. 취소해도 과금될 수 있습니다.')
        hint.setObjectName('muted');v.addWidget(hint)
        go=button('유료 전체 번역 및 합성 1회 요청' if whole else '유료 합성 1회 요청',d.accept,True);go.setAutoDefault(False)
        cancel=button('취소',d.reject);cancel.setDefault(True)
        def update():
            model=models.currentData()
            body,sz,detail,d.expected=typeset.request_plan(pic,host.lang.currentText(),p['work'],model,strength.currentData())
            if whole:
                import page_inventory
                if model=='gpt-6.3-astra' and strength.currentData() in ('high','xhigh','max') and 'extra_views' not in p:
                    p['extra_views']=page_inventory.uncovered_runs(pic,p['inventory'])
                sent=page_inventory.attach(body,pic.size,p['inventory'],d.expected,p.get('extra_views',()))
                inventory_label.setText(f'{scan_note} / 원본과 후보 {sent}개 및 확대 구역 {len(body.get("_views",()))}개 전송 / 나머지는 PC에서 대조')
            if whole and p['logo']==2:
                body['instructions']+=' For logos transcribe source and copy it to ko unchanged.'
            d.request=body,sz,detail
            d.prices=dict(host.prices)
            rates=meter.rates(model,d.prices)
            cost=meter.amount(d.expected,rates)
            limit=body['max_output_tokens']
            full=meter.amount(dict(d.expected,out=limit),rates)
            go.setEnabled(cost is not None)
            risk='출력 한도에 가까워 일부 문구가 누락될 수 있습니다. 범위를 나누세요.<br>' if d.expected['out']>=limit*.8 else ''
            fee.setText(risk+f'<b>기본 예상 &nbsp; {meter.money(cost)}</b> &nbsp; / &nbsp; 출력 한도 {limit:,}토큰 사용 시 약 {meter.money(full)}<br>'
                        +f"예상 {d.expected['total']:,} 토큰 &nbsp; (글 {d.expected['text']:,} + 이미지 {d.expected['image']:,} + 출력 {d.expected['out']:,})<br>"
                        +f'전송 {sz[0]}×{sz[1]} &nbsp; / &nbsp; 100만 토큰당 입력 US$ {rates[0]:g}, 출력 US$ {rates[1]:g}')
        def set_strength(value):
            options=typeset.efforts(models.currentData())
            strength.blockSignals(True)
            strength.clear()
            for code,name in options.items():
                strength.addItem(name if code is None else f'{name} ({code})',code)
            strength.setCurrentIndex(list(options).index(value) if value in options else 0)
            strength.blockSignals(False)
            update()
        key=host.getKey()
        if not key:go.setText('키 등록 후 다시 확인')
        models.currentIndexChanged.connect(lambda _:set_strength(strength.currentData()))
        strength.currentIndexChanged.connect(update)
        set_strength(effort);v.addLayout(line(cancel,None,go))
        if not d.exec() or not go.isEnabled():return host.note.setText('이미지 전송 취소 / 합성 API를 호출하지 않았습니다.')
        if host.busy or host.loop or host.pic is not pic:return
        if not key:
            if host.setup() and host.getKey():
                return start(host,source if automatic else None,whole=whole,model=models.currentData(),effort=strength.currentData())
            return host.note.setText('API 키 미등록 · 전송하지 않았습니다.')
        # Save only the pair confirmed for dispatch, never a cancelled preview.
        host.settings.setValue(IMAGE_SELECTION,models.currentData()+'/'+(strength.currentData() or ''))
    except ValueError as exc:return host.note.setText(str(exc))
    except Exception:return host.note.setText('키와 합성할 문구를 확인하세요.')
    w=host.worker=Edit(host)
    w.nllb=host.nllbEnabled()
    w.memo=memo
    w.language=host.lang.currentText()
    w.terms=dict(host.terms or {})
    w.source=source;w.whole=whole;w.automatic=automatic
    w.pic=pic;w.plan=p;w.request=d.request;w.prices=d.prices;w.expected=d.expected;w.key=key
    host.controls(True);host.note.setText('OpenAI 합성 요청 중 · 전송 후에는 취소해도 과금될 수 있습니다.')
    w.finished.connect(host.finishEdit);w.start()

def finish(host):
    from types import SimpleNamespace
    worker=host.worker
    try:
        if worker.isInterruptionRequested():
            return host.note.setText('적용 취소 / 전송된 요청은 과금될 수 있습니다. API 사용 기록을 확인하세요.')
        if not worker.result:return host.note.setText(worker.error)
        # Keep just one editable response for this image. No key, payload or thread.
        draft=SimpleNamespace(context=host.apiContext(),whole=worker.whole,
            source=worker.source,protect=worker.plan['protect'],receipt=worker.receipt,
            regions=worker.regions,audit=worker.audit,pending=getattr(worker,'pending',[]))
        host.apiDraft=draft
        review(host,draft,worker.result,worker.issues,worker.automatic,getattr(worker,'background',None))
    finally:
        host.worker=None;worker.deleteLater();host.controls(False)

def reopen(host):
    draft=host.apiDraft
    if host.busy or host.loop or not draft or not host.pic or draft.context!=host.apiContext():return
    host.controls(True)
    try:
        scale=getattr(draft,'scale',typeset.print_scale(host.pic,draft.regions) if draft.whole else 1)
        stages=[]
        result,issues=typeset.compose(host.pic,draft.regions,draft.protect,scale=scale,on_background=stages.append)
        review(host,draft,result,issues,False,stages[0])
    finally:host.controls(False)

def review(host,draft,image,issues,automatic,background=None):
    from lens import pix
    from PySide6.QtWidgets import QScrollArea,QCheckBox
    from PySide6.QtGui import QColor
    regions=draft.regions
    usage=meter.describe(draft.receipt['used'],draft.receipt['cost'])
    d=QDialog(host);d.setWindowTitle('API 합성 결과 검토 (추가 과금 없음)')
    d.setWindowFlag(Qt.WindowMaximizeButtonHint,True)
    area=host.screen().availableGeometry()
    d.resize(min(max(host.width()-40,970),area.width()-32),min(max(host.height()-50,700),area.height()-70))
    v=QVBoxLayout(d)
    notes=[getattr(draft,'audit','')]
    local=sum(bool(a.get('local')) for a in regions)
    if local:notes.append(f'PC 보완 대상 {local}건 / 상태 열을 확인하세요')
    v.addWidget(QLabel('   /   '.join(filter(None,[draft.receipt['model'],usage,*notes]))))
    if getattr(draft,'pending',None):
        extra=QPlainTextEdit()
        extra.setReadOnly(True)
        extra.setMaximumHeight(68)
        extra.setPlainText('확인할 PC 판독 후보 (오인식 가능)\n'+'\n'.join(
            f"#{a['id']} {a['box']}  {a['text']}  {a['alt']}" for a in draft.pending))
        v.addWidget(extra)
    result=pix(image)
    hi_scale=(image.width//host.pic.width if image.width>host.pic.width
              else max(2,typeset.print_scale(host.pic,draft.regions)))
    resolution=QCheckBox(f'작은 글자 고해상도 합성 및 저장 (가로, 세로 {hi_scale}배)')
    resolution.setChecked(image.width>host.pic.width)
    if draft.whole and host.pic.width*host.pic.height<=2400000 and max(host.pic.size)<=2250:
        v.addWidget(resolution)
    class Preview(QScrollArea):
        def resizeEvent(self,event):
            super().resizeEvent(event)
            if zoom.currentIndex()==0:show()
    zoom=QComboBox();zoom.addItems(['화면 맞춤','100%','200%'])
    if image.width*image.height>12000000:zoom.removeItem(2)
    preview=QLabel();preview.setAlignment(Qt.AlignCenter)
    scroll=Preview();scroll.setWidget(preview);scroll.setAlignment(Qt.AlignCenter)
    scroll.setMinimumHeight(115);v.addWidget(scroll,1)
    grid=QTableWidget(len(regions),6)
    grid.setHorizontalHeaderLabels(['원문','한국어','위치 (좌, 상, 우, 하)','글자색','외곽선','상태'])
    grid.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    grid.horizontalHeader().setMinimumSectionSize(62)
    for j,width in enumerate((106,141,155,82,82,169)):grid.setColumnWidth(j,width)
    grid.horizontalHeader().setStretchLastSection(True)
    grid.setMinimumWidth(570);grid.setFixedHeight(min(224,max(125,grid.rowHeight(0)*len(regions)+46)))
    v.addWidget(grid)
    original=False
    def show(before=None):
        nonlocal original
        if before is not None:original=before
        img=host.original if original is True else pix(background) if original=='clean' else result
        z=zoom.currentIndex()
        if z==0:img=img.scaled(scroll.viewport().size(),Qt.KeepAspectRatio,Qt.SmoothTransformation)
        elif z==2:img=img.scaled(img.size()*2,Qt.KeepAspectRatio,Qt.SmoothTransformation)
        preview.setPixmap(img);preview.resize(img.size())
        center(grid.currentRow())
    def center(i):
        if i<0 or not zoom.currentIndex():return
        l,t,r,b=regions[i]['box']
        scale=zoom.currentIndex()*(1 if original is True else max(1,result.width()//host.pic.width))
        scroll.ensureVisible((l+r)*scale//2,(t+b)*scale//2,
                             scroll.viewport().width()//2,scroll.viewport().height()//2)
    def cell(i,j,t):
        c=QTableWidgetItem(t)
        if j in (0,5):c.setFlags(c.flags() & ~Qt.ItemIsEditable)
        c.setToolTip(t);grid.setItem(i,j,c)
    for i,a in enumerate(regions):
        cell(i,0,a['source']);cell(i,1,a['ko']);cell(i,2,','.join(map(str,a['box'])))
        cell(i,3,a['ink']);cell(i,4,a['outline'])
    status=QLabel();status.setTextFormat(Qt.PlainText);status.setWordWrap(True);v.addWidget(status)
    hint=QLabel();hint.setObjectName('muted');hint.setWordWrap(True);hint.setTextFormat(Qt.PlainText);v.addWidget(hint)
    cancel=button('이전 결과 유지',d.reject);cancel.setDefault(True)
    apply=button('적용',d.accept,True)
    partial=button('부분 적용',lambda:d.done(2),True)
    def jump():
        if not issues:return
        i=next((i for i in issues if i>grid.currentRow()),min(issues))
        grid.setCurrentCell(i,1);grid.scrollToItem(grid.item(i,1))
    next_issue=button('다음 미배치',jump)
    def focus(i,*_):
        center(i)
        hint.setText(f'{i+1}번  /  {issues[i]}' if i in issues else
                     '셀을 두 번 눌러 수정하세요. 색상은 #RRGGBB, 외곽선이 없으면 빈칸입니다.')
    def refresh():
        grid.blockSignals(True)
        for i,a in enumerate(regions):
            text='원본 유지 (동일 표기)' if typeset.preserve(a) else '배치됨'
            if a.get('keep_logo'):text='로고 설정으로 원본 유지'
            if i not in issues and not typeset.preserve(a):
                s=' '.join(a['ko'].split())
                if typeset.mixed_script(s,a['bold']) and typeset.printable(s)!=s:
                    text='일부 기호는 문자 코드로 표시'
            warning=reading_warning(a,result.width()/host.pic.width)
            if a.get('unlocated'):
                warning='위치 미확인' if i in issues else '동일 표기 유지'
            label=' / '.join(filter(None,[warning,'원본 재검출' if a.get('reidentified') else '',a.get('local'),a.get('placement_note')]))
            cell(i,5,(label+' / ' if label else '')+issues.get(i,text))
            if a.get('legibility'):
                height,width,contrast=a['legibility']
                grid.item(i,5).setToolTip(label+f'\n획 높이 {height}px / 굵기 {width}px / 색 차이 {contrast} (추정)')
            if a.get('candidates'):
                grid.item(i,0).setToolTip('추가 판독 후보\n'+'\n'.join(f'{q}  {v}' for q,v in a['candidates']))
            if a.get('prior'):grid.item(i,1).setToolTip('기존 API 응답\n'+a['prior'])
            for j in range(6):
                grid.item(i,j).setBackground(QColor('#ffe5d8' if i in issues else '#fff0bd' if warning else '#ffffff'))
        grid.blockSignals(False)
        apply.setVisible(not issues);apply.setEnabled(not issues)
        partial.setVisible(bool(issues));partial.setEnabled(bool(issues))
        next_issue.setVisible(bool(issues))
        if issues:
            ids=', '.join(str(i+1) for i in list(issues)[:8])
            if len(issues)>8:ids+=' 외 '+str(len(issues)-8)+'건'
            status.setText(f'미배치 {len(issues)}건 ({ids}) / 해당 영역은 원본을 유지하고 번역은 하단에 표시합니다. 저장과 복사에도 포함됩니다.')
            partial.setText('부분 적용' if len(issues)<len(regions) else '하단에 적용')
            grid.setCurrentCell(min(issues),1)
        else:status.setText('원본과 합성본을 비교하세요. 이 창을 닫아도 현재 이미지에서 API 결과 검토로 다시 열 수 있습니다.')
        focus(grid.currentRow())
    def dirty(item):
        apply.setEnabled(False);partial.setEnabled(False)
        item.setToolTip(item.text())
        status.setText('변경한 내용을 확인하려면 다시 그리기를 누르세요. 추가 요금이 없습니다.')
    def redraw():
        nonlocal result,issues,regions,background
        updated=[]
        for i,a in enumerate(regions):
            try:
                box=tuple(int(s) for s in grid.item(i,2).text().split(','))
                l,t,r,b=box
                if not (a.get('unlocated') and not any(box)) and not (0<=l<r<=host.pic.width and 0<=t<b<=host.pic.height):raise ValueError()
            except ValueError:
                grid.setCurrentCell(i,2)
                status.setText(f'{i+1}번 위치를 원본 안의 정수 4개로 입력하세요 (좌, 상, 우, 하).')
                return
            updated.append(dict(a,box=box,auto_margin=a.get('auto_margin',False) and box==a['box'],
                unlocated=a.get('unlocated',False) and not any(box),reidentified=a.get('reidentified',False) and box==a['box'],
                ko=grid.item(i,1).text(),ink=grid.item(i,3).text().strip(),outline=grid.item(i,4).text().strip()))
        scale=hi_scale if resolution.isChecked() else 1
        stages=[]
        rendered,issues=typeset.compose(host.pic,updated,draft.protect,scale=scale,on_background=stages.append)
        background=stages[0]
        restored.setEnabled(True)
        draft.regions=regions=updated
        result=pix(rendered);refresh();show(False)
    def rescan():
        nonlocal regions
        import source_map
        from PySide6.QtWidgets import QProgressDialog
        from PySide6.QtCore import QEventLoop
        class Scan(QThread):
            rows=None
            def run(self):
                try:self.rows=source_map.relocate(source,entries,lang,self.isInterruptionRequested)
                except Exception:self.rows=None
        source=host.pic
        lang=host.lang.currentText()
        entries=[dict(a,ko=grid.item(i,1).text(),ink=grid.item(i,3).text().strip(),
                      outline=grid.item(i,4).text().strip()) for i,a in enumerate(regions)]
        wait=QProgressDialog('이전 좌표를 버리고 원본에서 글자를 다시 찾고 있습니다.','취소',0,0,d)
        wait.setWindowModality(Qt.WindowModal)
        job=Scan()
        loop=QEventLoop()
        wait.canceled.connect(job.requestInterruption)
        job.finished.connect(loop.quit)
        wait.show();job.start();loop.exec();job.wait()
        cancelled=wait.wasCanceled()
        wait.close();wait.deleteLater()
        if cancelled:return
        if not job.rows or not any(a.get('reidentified') for a in job.rows):
            status.setText('위치를 새로 찾지 못했습니다. 이전 화면을 유지합니다. PC 문자 인식 모델 설치와 원본을 확인하세요.')
            return
        regions=job.rows
        grid.blockSignals(True)
        for i,a in enumerate(regions):cell(i,2,','.join(map(str,a['box'])))
        grid.blockSignals(False)
        redraw()
        show('clean')
    grid.itemChanged.connect(dirty);grid.currentCellChanged.connect(focus)
    resolution.toggled.connect(lambda _:redraw())
    zoom.currentIndexChanged.connect(lambda _:show())
    restored=button('복원 배경',lambda:show('clean'))
    restored.setEnabled(background is not None)
    restored.setToolTip('한글을 올리기 전의 배경입니다. 적용하면 한글이 포함된 합성본을 사용합니다.')
    scan=button('원본 재검출',rescan)
    scan.setToolTip('기존 좌표를 모두 버리고 원본에서 다시 찾습니다. 위치를 못 찾은 문구는 하단에 표시합니다. 추가 과금 없음.')
    scan.setVisible(draft.whole)
    v.addLayout(line(button('원본',lambda:show(True)),restored,button('합성본',lambda:show(False)),zoom,
                     scan,next_issue,button('다시 그리기',redraw),None,cancel,partial,apply))
    refresh();show()
    action=d.exec()
    d.deleteLater()
    if not ((action==1 and apply.isEnabled()) or (action==2 and partial.isEnabled())):
        return host.note.setText('이전 결과 유지 / API 결과 검토에서 다시 열 수 있습니다.  '+usage)
    draft.scale=max(1,result.width()//host.pic.width)
    deliver(host,draft,result,issues,usage,automatic)

def deliver(host,draft,result,issues,usage,automatic):
    import row_delivery
    regions=draft.regions
    if draft.whole:
        key=host.sourceKey()
        rows=[(a['box'],a['source'],host.lang.currentText()) for a in regions]
        tr=[a['ko'] for a in regions]
        applied,rk,ck=(0,frozenset()),key,(key,host.provider.currentIndex())
    else:
        rows,tr,applied,rk,ck=draft.source
        rows,tr=list(rows),list(tr)
    targets=set();unplaced=set();kept=set()
    for idx,a in enumerate(regions):
        i=idx if draft.whole else a['id']
        targets.add(i);tr[i]=a['ko']
        if tuple(rows[i][0])!=a['box']:rows[i]=(a['box'],*rows[i][1:])
        if idx in issues:
            unplaced.add(i)
            try:tr[i]=typeset.normalize(a['ko'])
            except ValueError:tr[i]=row_delivery.Pending([a['ko']])
        elif typeset.preserve(a):kept.add(i)
    host.displayRows,host.displayTr,host.applied,host.rowKey,host.cacheKey=rows,tr,applied,rk,ck
    if draft.whole or automatic or not host.result:
        host.displayStyle=host.styleBox.currentIndex();host.displayFont=host.family
        host.unplaced=set();host.checkNeeded=set()
    host.result=result;host.enlarged=None
    host.unplaced=(host.unplaced-targets)|unplaced
    host.checkNeeded=(host.checkNeeded|targets)-unplaced-kept
    lower=[f'[{i+1}] {t}' for i,t in enumerate(tr) if t and
           (i in host.unplaced or (applied[0]==1 and getattr(rows[i][0],'caption',False)))
           and i not in applied[1]]
    lower.extend(f'[{i+1}] {a["ko"]}' for i,a in enumerate(regions)
                 if draft.whole and a.get('keep_logo') and a['ko']!=a['source'])
    lower.extend(f'[{i+1}] 번역 미완료' for i,t in enumerate(tr) if isinstance(t,row_delivery.Pending))
    host.caption.setTextFormat(Qt.PlainText)
    host.caption.setText('  /  '.join(lower)[:230]);host.caption.setToolTip('\n'.join(lower));host.caption.setVisible(bool(lower))
    host.note.setToolTip('')
    status='전체 번역 및 합성' if draft.whole else 'API 합성'
    if draft.whole and draft.receipt.get('status') in ('출력 한도 도달','응답 문구 없음','연결 오류 · 과금 미확인'):
        status='API 결과 없음'
    elif draft.whole and draft.receipt.get('status') in ('일부 영역 오류','출력 한도 도달 / 일부 응답 복구'):
        status='API 일부 응답'
    if result.width()>host.pic.width:status+=f' / 작은 글자 고해상도 {result.width()//host.pic.width}배'
    if getattr(draft,'audit',''):status+=' / '+draft.audit
    recovered=sum(bool(a.get('local')) and idx not in issues for idx,a in enumerate(regions))
    if recovered:status+=f' / PC 보완 {recovered}건'
    adjusted=sum('placement_note' in a and i not in issues for i,a in enumerate(regions))
    if adjusted:status+=f' / 자동 배치 {adjusted}건 확인 필요'
    uncertain=sum(bool(reading_warning(a,result.width()/host.pic.width)) for a in regions)
    if uncertain:status+=f' / 판독과 가독성 확인 {uncertain}건'
    if getattr(draft,'receipt',{}).get('cost_delta') is not None:
        status+=f" / 예상 차액 US$ {draft.receipt['cost_delta']:+.5f}"
    if issues:status+=f' / 미배치 {len(issues)}건 하단 표시'
    host.display();host.record();host.note.setText(status+' / 품질 미검증 / '+usage)
    if automatic:host.showCapture()
