"""Page-wide ownership, rendering and verification for the application worker."""
import re
import numpy as np
import cv2 as cv
import coverage_log as log
from page_plan import JP,covered,ordinary,resolve,measure,compact,key
from delivery_checks import residual

def assign(pic,rows,trace,progress):
    progress('전체 문장과 부분 판독 대조 중…')
    out=resolve(pic,rows,trace)
    # Grounded lines lost by earlier merging are independently read again.
    # Neither a model transcript alone nor a text-only match elsewhere is enough.
    for v in trace['candidates'][:]:
        a=v['box']
        s=v['source']
        if not a or 'ground' not in v['stages'] or not re.fullmatch('[ぁ-ヺー一-鿿々　 ]{3,40}',s):continue
        if any(covered(a,q)>.48 or covered(q,a)>.60 for q,_,_ in out):continue
        if not any(c['box'] and 'layout' in c['stages'] and key(c['source'])==key(s)
                   and covered(a,c['box'])>.58 for c in trace['candidates']):continue
        info=measure(pic,a)
        if not info or any(max(covered(info[0],q),covered(q,info[0]))>.06 for q,_,_ in out):continue
        word,score=compact(pic,info)
        if score>=.85 and key(s)==key(word):
            out=list(out)+[[info[0],s,'일본어']]
            log.event('independent_recovery',box=info[0],source=s)
    import ink_repair
    out=ink_repair.labels(pic,out)
    if getattr(progress,'precise',False):
        import balloon_flow
        out=balloon_flow.reclaim(pic,out,progress)
        import outlined_runs
        out=outlined_runs.select(pic,out,trace,progress)
    log.rows('assigned',out)
    return out

def verify(pic,image,rows,tr,active,fallback,mode,styled,family,trace):
    """Recheck *after* all post-processors. Never count a changed corner as delivery."""
    import row_delivery,line_composer,form_paint
    flags=trace['placement_review']=[]
    if image.size!=pic.size:return image
    for i in active:
        q,s,l=rows[i]
        t=tr[i]
        if l!='일본어' or not JP.search(s) or not t or t==s or isinstance(t,row_delivery.Pending):continue
        if mode and getattr(q,'caption',False):continue
        if i in fallback and styled!=1:continue
        x,y,r,b=map(int,q)
        if min(x,y)<0 or r>pic.width or b>pic.height or r<=x or b<=y:
            flags.append(i)
            continue
        source=np.asarray(pic.crop(q))
        after=np.asarray(image.crop(q))
        delta=cv.absdiff(source,after).max(2)>16
        ratio=residual(source,after)
        fraction=float(delta.mean())
        if i not in fallback and fraction>.001 and ratio<.60:continue
        # A second renderer may only own an isolated region. It must remove
        # the old strokes, and leave visible new lettering, before committing.
        if (styled==1 and ordinary(q) and re.fullmatch('[ぁ-ヿ一-鿿々　 ]+',s)
                and not any(j!=i and covered(p,q)>.08 for j,(p,_,_) in enumerate(rows))):
            retry=line_composer.patch(pic,q,t,family)
            if retry and not any(i!=j and covered(p,retry[0])>.02 for j,(p,_,_) in enumerate(rows)):
                rect,tile,mask,*_=retry
                test=pic.crop(q)
                test.paste(tile,(rect[0]-x,rect[1]-y),mask)
                test=np.asarray(test)
                new=residual(source,test)
                if new<.25 and np.std(test,axis=(0,1)).max()>12 and np.mean(cv.absdiff(source,test).max(2)>16)>.01:
                    form_paint.apply(image,{i:retry},fallback)
                    log.event('placement_retry',index=i,old=round(ratio,3),new=round(new,3))
                    continue
        if i in fallback:continue
        if not delta.any():
            fallback.append(i)
        else:
            flags.append(i)
        log.event('placement_review',index=i,residual=round(ratio,4),changed=round(fraction,4))
    if styled==1:
        flag_crossings(rows,tr,active,fallback,flags)
    return image

def flag_crossings(rows,tr,active,fallback,flags):
    """A horizontal reading cutting through vertical dialogue is not two deliveries."""
    from text_regions import Speech
    drawn=[i for i in active if i not in fallback and tr[i] and tr[i]!=rows[i][1]]
    for i in drawn:
        a=rows[i][0]
        if not isinstance(a,Speech) or a[3]-a[1]<1.25*(a[2]-a[0]):continue
        for j in drawn:
            b=rows[j][0]
            if j==i or b[2]-b[0]<1.5*(b[3]-b[1]):continue
            if max(covered(a,b),covered(b,a))<.28:continue
            for k in (i,j):
                if k not in flags:flags.append(k)
            log.event('crossed_readings',indices=[i,j])

def render(pic,rows,tr,visible,need,styled,family,mode,local_check,hand,allow_recheck,terms,progress,trace,active_rows):
    import vision,form_paint,form_text,line_composer
    fallback=[]
    photo=None
    if styled in (0,1) and mode==0 and not hand and allow_recheck:
        import photo_type
        photo=photo_type.local(pic,rows,visible,family)
        if photo:
            visible=list(visible)
            for j in photo[3]:visible[j]=''
    def finish(image):
        active=active_rows()
        if styled in (0,1) and image.size==pic.size:
            import reading_plate
            if image is pic:image=pic.copy()
            if photo:
                rect,patch,mask,slots=photo
                image.paste(patch,rect,mask)
                fallback[:]=[i for i in fallback if i not in slots]
            other=[i for i in active if not photo or i not in photo[3]]
            placed=reading_plate.apply(pic,image,rows,tr,other,fallback,mode,family,quick=styled==0)
            if placed:
                log.event('reading_plates',indices=sorted(placed))
        log.finish(rows,tr,active,fallback,pic,image,mode)
        return image,fallback
    patches={}
    separate=set()
    if styled==1 and mode==0 and not family:
        import row_delivery
        separate={i for i,(q,s,_) in enumerate(rows) if getattr(q,'parallel_read',False)
                  and visible[i] and visible[i]!=s and not isinstance(tr[i],row_delivery.Pending)}
        for i in separate:visible[i]=''
    if styled==1 and rows:
        import poster_map
        if all(isinstance(q,poster_map.PrintBox) for q,_,_ in rows):
            import poster_ink
            bands={i for i,(q,_,_) in enumerate(rows) if getattr(q,'reading_band',False)}
            image=poster_ink.render(pic,rows,[None if i in bands else t for i,t in enumerate(visible)],family,progress,trace,fallback)
            if mode==0 and not family:
                import local_finish
                # The display glyph has its own verified stroke mask. A new
                # generic rendering from the original can put those strokes back.
                refine=[i for i in active_rows() if i not in bands and (i in fallback or not (
                    hasattr(rows[i][0],'bright_glyph') or getattr(rows[i][0],'narrow_stock',False)))]
                image=local_finish.finish(pic,image,rows,tr,refine,fallback)
            for i in bands.intersection(active_rows()):
                if visible[i] and i not in fallback:fallback.append(i)
            return finish(image)
    if styled==1:
        patches=line_composer.plan(pic,rows,visible,family)
        if local_check and not hand and form_text.structured(rows):
            fields=form_paint.plan(pic,rows,visible,family)
            patches.update({i:p for i,p in fields.items() if i not in patches})
        if not hand:
            import comic_recovery
            patches.update(comic_recovery.paint(pic,rows,visible,family))
            import ink_repair
            patches.update(ink_repair.paint(pic,rows,visible,family))
            import balloon_flow
            patches.update(balloon_flow.paint(pic,rows,visible,family))
            import outlined_runs
            patches.update(outlined_runs.paint(pic,rows,visible,family))
        for i in patches:visible[i]=''
    remaining=[i for i in need if i not in patches and i not in separate]
    if not patches or any(visible):
        image=vision.render(pic,rows,visible,styled,family=family,logo_mode=mode,unplaced=fallback,notify=progress)
    else:
        image=pic.copy()
    if local_check and styled in (0,1) and any(visible):
        import delivery_checks
        image=delivery_checks.check(pic,image,rows,visible,fallback,family,progress)
        if remaining and styled==1:
            import line_cleanup,quality
            image=line_cleanup.apply(pic,image,rows,tr,remaining,fallback,trace['candidates'],
                                     family,terms,lambda **ev:log.event('final_typeset',**ev))
            if allow_recheck:
                import second_reading
                image=second_reading.apply(pic,image,rows,tr,remaining,fallback,trace['candidates'],
                                           family,terms,progress,lambda **ev:log.event('second_reading',**ev))
                if not patches and not hand and all(i in need or not tr[i] or quality.direct(row[1],terms) for i,row in enumerate(rows)):
                    import evidence_final
                    image=evidence_final.apply(pic,image,rows,tr,fallback,trace['candidates'],
                                               family,terms,progress,lambda **ev:log.event('evidence_final',**ev))
    if patches:form_paint.apply(image,patches,fallback)
    active=[i for i in active_rows() if i not in separate]
    if styled in (0,1):
        progress('최종 이미지와 원문 대조 중…')
        image=verify(pic,image,rows,tr,active,fallback,mode,styled,family,trace)
    if styled==1 and mode==0 and not family:
        import local_finish
        image=local_finish.finish(pic,image,rows,tr,active,fallback)
    if separate:
        import missing_lines
        for i in sorted(separate):
            if missing_lines.draw(pic,image,rows[i][0],tr[i]):
                if i in fallback:fallback.remove(i)
            elif i not in fallback:fallback.append(i)
        active=active_rows()
    return finish(image)
