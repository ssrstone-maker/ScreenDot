"""Final lettering pass over measured paper interiors and isolated labels."""
import re
import numpy as np
import cv2 as cv
from PIL import Image
import api_typeset as ts
import paper_layout
import ink_stock

def dialogue_page(pic):
    # Text on isolated sheets of white, separated by panel ink. Do this
    # before the printed-poster recognizer can project text into a grid.
    if pic.width*pic.height>18000000:return False
    rgb=np.asarray(pic)
    _,ids,stats,_=cv.connectedComponentsWithStats(cv.inRange(rgb,(212,212,212),(255,255,255)))
    count=0
    for j,(x,y,w,h,area) in enumerate(stats[1:].tolist(),1):
        if min(w,h)<24 or w*h>.17*ids.size or not .35<area/(w*h)<.96:continue
        mask=(ids[y:y+h,x:x+w]==j).astype('uint8')
        cv.drawContours(mask,cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,1,-1)
        ink=mask*(rgb[y:y+h,x:x+w].max(2)<158)
        _,_,iw,ih=cv.boundingRect(ink)
        if iw<8 or ih<1.1*iw or ih<.35*h or not .06<ink.sum()/(iw*ih)<.53:continue
        if cv.connectedComponents(ink)[0]<5:continue
        count+=1
        if count>=3:return True
    return False

def palette(pic,box):
    # Learn polarity from the *border*, which can be a minority of the
    # region when the type is very heavy or has an outline.
    x,y,r,b=box
    w,h=r-x,b-y
    if min(w,h)<10 or w*h>900000 or h>w*1.3:return
    rgb=np.asarray(pic.crop(box))
    edge=np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]])
    dark=rgb.max(2)<82
    light=rgb.min(2)>203
    bg=np.median(edge,axis=0)
    if w>=2*h and np.ptp(bg)>75 and (np.max(abs(edge-bg),axis=1)<43).mean()>.48:
        if dark.mean()>.14 and light.mean()>.042 and (cv.dilate(dark.astype('uint8'),np.ones((7,7),np.uint8))[light]>0).mean()>.51:
            return '#FFFFFF','#090909'
    if (max(bg)<85 and .065<light.mean()<.76 and (edge.max(1)<105).mean()>.60):
        return '#FFFFFF',''
    return None

def finish(pic,image,rows,tr,active,fallback):
    import last_typeset
    selected=list(active)
    out=_finish(pic,image,rows,tr,selected,fallback)
    if pic.size!=out.size:return out
    import fine_stock,poster_map
    if 3<=len(selected)<=120:
        for i in selected:
            q=rows[i][0]
            if (isinstance(q,poster_map.PrintBox) and i not in fallback and tr[i]
                    and tr[i]!=rows[i][1] and re.search('[가-힣]',tr[i])):
                fine_stock.specks(pic,out,q,[z[0] for j,z in enumerate(rows) if i!=j])
    import press_ink
    for i in selected:
        q=rows[i][0]
        if (i not in fallback and tr[i] and 10<=q[3]-q[1]<=65 and q[2]-q[0]>=5*(q[3]-q[1])
                and not any(j!=i and ts.overlap(q,z[0]) for j,z in enumerate(rows))):
            press_ink.restore_chevron(pic,out,q,tr[i])
    return last_typeset.last(pic,out,rows,tr,selected,fallback)

def _finish(pic,image,rows,tr,active,fallback):
    import row_delivery
    if not active or pic.size!=image.size or pic.width*pic.height>18000000:return image
    eligible=set(active)
    regions=[];protect=[];indices=[]
    for i,(box,src,lang) in enumerate(rows):
        x,y,r,b=q=tuple(map(int,box))
        if not (0<=x<r<=pic.width and 0<=y<b<=pic.height):continue
        if (i not in eligible or lang!='일본어' or not tr[i] or tr[i]==src or
            isinstance(tr[i],row_delivery.Pending) or not re.search('[가-힣]',tr[i]) or
            not re.search('[ぁ-ヿ一-鿿]',src)):
            protect.append(q)
            continue
        style=ts.local_region(i,q,src,tr[i],'')
        style.update(ink='#191919',bold=True,auto_margin=True)
        if getattr(box,'headline_ink',None):
            style.update(ink='#'+bytes(box.headline_ink).hex(),role='title',headline=True,
                         vertical=b-y>1.6*(r-x))
        if getattr(box,'effect',False):style['role']='effect'
        if getattr(box,'short_column',False):style['vertical']=True
        regions.append(style);indices.append(i)
    if not regions:return image
    patches=paper_layout.plan(pic,regions,protect,ts.fit_layer)
    claimed={i for p in patches for i in p.members}
    paper_members=claimed.copy()
    if len(claimed)==len(rows) and not protect:
        # No pixel outside these interiors belongs to a translated line.
        # Starting from the old composite would retain clipped panel borders.
        image=pic.copy()
    elif patches:
        for p in patches:
            l,t,r,b=p.rect
            pad=max(4,min(22,round(min(r-l,b-t)*.11)))
            rect=max(0,l-pad),max(0,t-pad),min(pic.width,r+pad),min(pic.height,b+pad)
            if not any(ts.overlap(rect,a['box']) for j,a in enumerate(regions) if j not in claimed) and not any(
                    ts.overlap(rect,box) for box in protect):
                image.paste(pic.crop(rect),rect)
    if not patches and not protect and len(regions)==len(rows):
        import illustrated_rows
        try:rebuilt=illustrated_rows.paint(pic,regions,ts)
        except (ValueError,OSError,cv.error):rebuilt=None
        if rebuilt is not None:
            fallback[:]=[i for i in fallback if i not in indices]
            return rebuilt
        try:rebuilt=ink_stock.rebuild(pic,regions,ts.fit_layer,ts.paste_letters,ts.caption_bounds)
        except (ValueError,OSError,cv.error):rebuilt=None
        if rebuilt is not None:
            for a in regions:
                others=[v['box'] for v in regions if v is not a]
                if any(ts.overlap(a['box'],q) for q in others):continue
                try:note=illustrated_rows.caption_patch(pic,a,others,ts)
                except (ValueError,cv.error,OSError):continue
                if note:
                    rect,panel,mask=note
                    rebuilt.paste(panel,rect,mask)
            fallback[:]=[i for i in fallback if i not in indices]
            return rebuilt
    updates=[];effects=[]
    import illustrated_rows
    for i,a in enumerate(regions):
        if i in claimed:continue
        others=protect+[v['box'] for j,v in enumerate(regions) if j!=i]
        if getattr(rows[indices[i]][0],'ribbon',False):
            import fine_stock
            try:item=fine_stock.ribbon_label(pic,a,others,1,ts.fit_layer)
            except (ValueError,OSError,cv.error):item=None
            if item:
                updates.append(item)
                claimed.add(i)
                continue
        if len(regions)>9:continue
        if patches:
            try:coloured=illustrated_rows.opposing_ink(pic,a,others,ts)
            except (ValueError,cv.error,OSError):coloured=None
            if coloured:
                style,(rect,panel,mask)=coloured
                x,y,r,b=style['box']
                try:layer=ts.fit_layer(style,r-x,b-y)
                except (ValueError,cv.error,OSError):continue
                panel.paste(layer,((x+r-layer.width)//2-rect[0],(y+b-layer.height)//2-rect[1]),layer)
                effects.append((rect,panel,mask))
                claimed.add(i)
                continue
        # The rectangular OCR bounds of a balloon often cover nearby sound
        # effects. Check the actual interior pixels instead of the rectangle.
        obstacles=protect+[v['box'] for j,v in enumerate(regions) if j!=i and j not in paper_members]
        try:note=illustrated_rows.caption_patch(pic,a,obstacles,ts)
        except (ValueError,cv.error,OSError):continue
        if note and patches:
            rect,panel,mask=note
            delta=np.any(np.asarray(panel)!=np.asarray(pic.crop(rect)),2)&(np.asarray(mask)>0)
            for patch in patches:
                x,y,r,b=patch.rect
                if not ts.overlap(patch.rect,rect):continue
                clip=tuple(v-(y if k%2 else x) for k,v in enumerate(rect))
                if (delta&(np.asarray(patch.mask.crop(clip))>0)).any():
                    note=None
                    break
        if note:
            effects.append(note)
            claimed.add(i)
    for i,a in enumerate(regions):
        box=rows[indices[i]][0]
        if i in claimed or not hasattr(box,'tones'):continue
        import display_columns,poster_map
        others=protect+[z['box'] for z in regions if z is not a]
        if any(ts.overlap(box,q) for q in protect) or any(poster_map.overlap(box,q)>.16*poster_map.area(q) for q in others):continue
        try:panel=display_columns.paint(pic,box,a,ts,others)
        except (ValueError,cv.error,OSError):continue
        effects.append(panel)
        claimed.add(i)
    if not patches:
        import nested_ink,press_ink,surface,marker_ink
        import fine_stock,illustrated_rows,poster_map
        badges=[]
        for i,a in enumerate(regions):
            if i in claimed:continue
            badge=illustrated_rows.medallions(pic,a,ts.fit_layer)
            if not badge:continue
            rect,panel,mask,labels=badge
            if any(ts.overlap(rect,q) for q in protect):continue
            badges.append((i,rect,panel,mask,labels))
        matched={i for i,*_ in badges}
        occupied=protect+[z['box'] for j,z in enumerate(regions) if j not in matched]
        if any(ts.overlap(regions[i]['box'],q) for i in matched for q in occupied):badges=[]
        for i,rect,panel,mask,labels in badges:
            # Replace the earlier paint pass with source pixels only
            # inside this group. Adjacent labels may share their padding.
            repair=Image.new('L',panel.size,255)
            for x,y,r,b in occupied:
                l,t,u,v=rect
                if x<u and y<v and r>l and b>t:
                    repair.paste(0,(max(x-l,0),max(y-t,0),min(r,u)-l,min(b,v)-t))
            image.paste(pic.crop(rect),rect,repair)
            for z in labels:
                l,t,u,v=z['box']
                layer=ts.fit_layer(z,u-l,v-t)
                pos=(l-rect[0]+(u-l-layer.width)//2,t-rect[1]+(v-t-layer.height)//2)
                panel.paste(layer,pos,layer)
                mask.paste(255,pos,layer.getchannel('A'))
            effects.append((rect,panel,mask))
            claimed.add(i)
        for i,a in enumerate(regions):
            if i in claimed:continue
            try:pair=fine_stock.paired_title(pic,a,protect+[z['box'] for z in regions if z is not a],ts)
            except (ValueError,OSError,cv.error):continue
            if pair:
                # A recognition rectangle spanning two separated glyphs can
                # overlap both a portrait and the next line. Discard the
                # previous erasure and typeset those lines from source.
                if (not effects and len(regions)<=80 and not protect
                        and all(getattr(rows[indices[k]][0],'ribbon',False) for k in claimed)
                        and all(isinstance(row[0],poster_map.PrintBox) for row in rows)):
                    try:rebuilt=fine_stock.print_around(pic,regions,a,pair,ts)
                    except (ValueError,OSError,cv.error):rebuilt=None
                    if rebuilt is not None:
                        fallback[:]=[j for j in fallback if j not in indices]
                        return rebuilt
                effects.append(pair)
                claimed.add(i)
        import illustrated_rows
        for i,a in enumerate(regions):
            if i in claimed or any(ts.overlap(a['box'],q) for q in protect+[z['box'] for z in regions if z is not a]):continue
            try:label=illustrated_rows.sloping_label(pic,a,ts)
            except (ValueError,OSError,cv.error):continue
            if label is not None:
                updates.append((a['box'],label))
                claimed.add(i)
        framed={i for i,_ in nested_ink.detect(pic,regions,claimed,local=True)}
        texture=surface.TextureRepair(pic)
        for i,a in enumerate(regions):
            if i in claimed or i in framed:continue
            x,y,r,b=a['box']
            others=protect+[z['box'] for z in regions if z is not a]
            if any(ts.overlap(a['box'],p) for p in protect):continue
            if any(ts.overlap((x+3,y+3,r-3,b-3),p) for p in others):continue
            try:
                spot=press_ink.spot_title(pic,a,others,texture)
                if not spot:continue
                rect,panel,mask,style=spot
                layer=ts.fit_layer(style,r-x,b-y)
            except (OSError,ValueError,cv.error):continue
            mask.paste(255,(x-rect[0],y-rect[1],r-rect[0],b-rect[1]))
            for l,t,u,v in others:
                if ts.overlap(rect,(l,t,u,v)):
                    mask.paste(0,(max(0,l-rect[0]),max(0,t-rect[1]),
                                  min(mask.width,u-rect[0]),min(mask.height,v-rect[1])))
            panel.paste(layer,(x-rect[0]+(r-x-layer.width)//2,y-rect[1]+(b-y-layer.height)//2),layer)
            effects.append((rect,panel,mask))
            claimed.add(i)
        discs={}
        for i,a in enumerate(regions):
            if i in claimed or i in framed:continue
            q=a['box']
            if any(ts.overlap(q,z) for z in protect):continue
            tile=pic.crop(q)
            panel=marker_ink.tokens(tile,a)
            if panel is not None:discs[i]=panel
        for i,panel in discs.items():
            q=regions[i]['box']
            x,y,r,b=q
            start,stop=y,b
            for j,z in enumerate(regions):
                if j==i or not ts.overlap(q,z['box']):continue
                l,t,u,v=z['box']
                if j not in discs:break
                if t<y:start=max(start,(v+y)//2)
                else:stop=min(stop,(t+b)//2)
            else:
                if stop-start<.53*(b-y):continue
                tile=panel.crop((0,start-y,r-x,stop-y))
                style=dict(regions[i],role='title',single_line=True)
                try:layer=ts.fit_layer(style,tile.width-6,max(10,int(tile.height*.74)))
                except (OSError,cv.error,ValueError):continue
                ts.paste_letters(tile,style,layer)
                effects.append(((x,start,r,stop),tile,None))
                claimed.add(i)
        for group,(rect,panel,mask) in nested_ink.plan(pic,regions,protect,claimed,texture,local=True):
            letters=[]
            try:
                for i,style in group:
                    x,y,r,b=style['box']
                    layer=ts.fit_layer(style,r-x,b-y)
                    letters.append((style['box'],nested_ink.tint(layer,style)))
            except (ValueError,OSError,cv.error):continue
            for q,layer in letters:
                x,y,r,b=q
                l,t,_,_=rect
                at=x-l+(r-x-layer.width)//2,y-t+(b-y-layer.height)//2
                panel.paste(layer,at,layer)
                mask.paste(255,at,layer.getchannel('A'))
            effects.append((rect,panel,mask))
            claimed.update(i for i,_ in group)
        for i,a in enumerate(regions):
            if i in claimed or a.get('role')=='effect':continue
            q=a['box']
            if any(ts.overlap(q,p) for p in protect):continue
            x,y,r,b=q
            if any(min(r,u)-max(x,l)>4 and min(b,v)-max(y,t)>max(3,.12*(b-y))
                   for j,other in enumerate(regions) if i!=j for l,t,u,v in [other['box']]):continue
            try:
                vertical=press_ink.standing(pic,a,protect+[z['box'] for z in regions if z is not a],ts)
                if vertical:
                    updates.append(vertical)
                    claimed.add(i)
                    continue
                panel=press_ink.panel(pic.crop(q),a,ts)
            except (OSError,ValueError,cv.error):continue
            if panel is not None:
                updates.append((q,panel))
                claimed.add(i)
    import credit_grid
    for i,rect,panel in credit_grid.bright_columns(pic,regions,claimed,ts.fit_layer):
        if not any(ts.overlap(rect,p) for p in protect):
            updates.append((rect,panel))
            claimed.add(i)
    if any(getattr(q,'credit',False) for q,_,_ in rows):
        skip=claimed|{i for i,j in enumerate(indices) if not getattr(rows[j][0],'credit',False)}
        for ids,rect,panel,box,style in credit_grid.panels(pic,regions,protect,skip):
            x,y,r,b=box
            try:layer=ts.fit_layer(style,r-x,b-y)
            except (ValueError,OSError,cv.error):continue
            panel.paste(layer,(x-rect[0]+(r-x-layer.width)//2,y-rect[1]+(b-y-layer.height)//2),layer)
            updates.append((rect,panel))
            claimed.update(ids)
    for pair,bounds,panel,mask in ink_stock.joined_titles(pic,regions,protect):
        if claimed.intersection(pair):continue
        layers=[]
        try:
            for i in pair:
                a=regions[i]
                l,t,u,v=a['box']
                layer=ts.fit_layer(a,u-l,v-t)
                layers.append((layer,(l+(u-l-layer.width)//2,t+(v-t-layer.height)//2)))
        except (ValueError,OSError,cv.error):continue
        for i in pair:
            rect=regions[i]['box']
            image.paste(pic.crop(rect),rect)
        image.paste(panel,bounds,mask)
        for layer,origin in layers:image.paste(layer,origin,layer)
        claimed.update(pair)
    for i,a in enumerate(regions):
        if i in claimed:continue
        x,y,r,b=q=a['box']
        if 8<=b-y<=32 and r-x>=4*(b-y) and not any(ts.overlap(q,p) for p in protect):
            # Use the same boundary checks as API placement for small labels.
            pad=3
            bounds=max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad)
            if not any(ts.overlap(bounds,p) for p in protect+[z['box'] for z in regions if z is not a]):
                ink=ts.sample_ink(pic,q)
                if ink:
                    style=dict(a,role='caption',ink=ink,align='center')
                    safe=ts.caption_bounds(pic,bounds,style)
                    if safe==bounds:
                        style['role']='text'
                        safe=ts.caption_bounds(pic,bounds,style)
                    if safe!=bounds:
                        try:
                            tile=pic.crop(safe)
                            panel=ts.clean(tile,style,ts.fit_layer(style,*tile.size))
                        except (ValueError,cv.error,OSError):pass
                        else:
                            updates.extend([(bounds,pic.crop(bounds)),(safe,panel)])
                            claimed.add(i)
                            continue
        stamp=getattr(rows[indices[i]][0],'imprint',None)
        if stamp and not any(ts.overlap(stamp,p) for p in protect):
            import credit_grid
            try:mark=credit_grid.stamp(pic,stamp,a,ts.fit_layer,ts.paste_letters)
            except (ValueError,OSError,cv.error):mark=None
            if mark is not None:
                updates.append((stamp,mark))
                claimed.add(i)
                continue
        if patches:
            others=protect+[z['box'] for z in regions if z is not a]
            try:effect=ink_stock.sound_patch(pic,a,others,ts.fit_layer,ts.paste_letters)
            except (ValueError,OSError,cv.error):effect=None
            if effect:
                effects.append(effect)
                claimed.add(i)
                continue
        if any(ts.overlap(q,p) for p in protect):continue
        if any(ts.overlap(q,v['box']) and min(min(r,u)-max(x,l),min(b,d)-max(y,t))>2
               for v in regions if v is not a for l,t,u,d in [v['box']]):continue
        if a.get('headline'):
            try:
                a=ts.inspect_layout(pic.crop(q),a)
                layer=ts.fit_layer(a,r-x,b-y)
                panel=ts.clean(pic.crop(q),a,layer)
            except (ValueError,OSError,cv.error):pass
            else:
                updates.append((q,panel))
                claimed.add(i)
                continue
        colors=palette(pic,q)
        if not patches and len(regions)>=2 and not colors:
            try:
                panel=ink_stock.stock_patch(pic.crop(q),a,ts.fit_layer,ts.paste_letters)
            except (ValueError,OSError,cv.error):panel=None
            if panel is not None:
                updates.append((q,panel))
                claimed.add(i)
                continue
        if not colors and indices[i] not in fallback:continue
        if colors:
            a.update(ink=colors[0],outline=colors[1],role='title')
        else:
            a['ink']=ts.sample_ink(pic,q)
            if not a['ink']:continue
        pad=min(12,max(2,round(min(r-x,b-y)*.14)))
        if colors and a['outline']:pad=2
        bounds=(max(0,x-pad),max(0,y-pad),min(pic.width,r+pad),min(pic.height,b+pad))
        if any(ts.overlap(bounds,p) for p in protect) or any(
                ts.overlap(bounds,v['box']) for v in regions if v is not a):bounds=q
        tile=pic.crop(bounds)
        try:
            layer=ts.fit_layer(a,*tile.size)
            if colors and a['outline']:
                panel=ts.label_background(tile,a)
                if panel is None:
                    tile=pic.crop(q)
                    panel=ts.label_background(tile,a)
                    if panel is None:continue
                    bounds=q
                    layer=ts.fit_layer(a,*tile.size)
                ts.paste_letters(panel,a,layer)
            else:
                panel=ts.clean(tile,a,layer)
        except (ValueError,OSError,cv.error):continue
        # A previous mistaken inversion can extend far beyond the ink.
        # Undo that spill only on unowned pixels that the pass whitened.
        if colors and not a['outline']:
            p=min(80,round(.42*(b-y)))
            l,t,u,v=max(0,x-p),max(0,y-p),min(pic.width,r+p),min(pic.height,b+p)
            raw=pic.crop((l,t,u,v))
            shown=np.asarray(image.crop((l,t,u,v)))
            spill=(shown.min(2)>214)&(np.asarray(raw).max(2)<159)
            for left,top,right,bottom in protect+[z['box'] for z in regions if z is not a]:
                if left<u and top<v and right>l and bottom>t:
                    spill[max(0,top-t-2):bottom-t+2,max(0,left-l-2):right-l+2]=False
            if spill.mean()>.08:
                image.paste(raw,(l,t),Image.fromarray(spill))
        updates.append((bounds,panel))
        claimed.add(i)
    # A first-pass eraser may extend past the type bounds. Discard that
    # canvas only if every row has an independent replacement from source.
    if (updates or (effects and patches)) and len(claimed)==len(rows) and not protect:
        image=pic.copy()
    for bounds,panel in updates:image.paste(panel,bounds)
    for bounds,panel,mask in effects:image.paste(panel,bounds,mask)
    paper_layout.paint(image,patches)
    for i in claimed:
        if indices[i] in fallback:fallback.remove(indices[i])
    return image
