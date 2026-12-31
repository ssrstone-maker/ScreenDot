"""Map typography from a layout response to bundled, glyph-checked Korean faces."""
from collections import defaultdict
import re

import numpy as np
import lettering as fonts


FAMILIES={
    'pen':('Gamja Flower','Gaegu','Nanum Pen Script','Hi Melody'),
    'brush':('Yeon Sung','Nanum Brush Script','East Sea Dokdo'),
    'serif':('Noto Serif KR','Gowun Batang'),
    'rounded':('Jua','Gowun Dodum'),
    'display':('Black Han Sans','Do Hyeon'),
    'sans':(fonts.SANS,),
}


def fallback(pic,rows):
    """Legacy layouts lack typography. Look for irregular pen strokes on paper."""
    samples=[]
    vertical=slanted=0
    angles=[]
    for z in rows:
        if not z.get('auto_margin') or z.get('role') not in ('title','text'):
            continue
        x,y,r,b=z['box']
        if not 0<=x<r<=pic.width or not 0<=y<b<=pic.height or (b-y)*(r-x)>350000:
            continue
        column=z.get('vertical') and b-y>1.4*(r-x)
        tilt=4<=abs(z.get('angle',0))<=38
        if not (column or tilt):
            continue
        raw=np.asarray(pic.crop(z['box']))
        gray=raw.max(2)
        mask=np.uint8(gray<min(160,np.median(gray)-45))
        if not .02<mask.mean()<.53 or np.median(np.ptp(raw,axis=2))>54:
            continue
        vertical+=int(column)
        slanted+=int(tilt)
        if tilt:angles.append(z['angle'])
        count=min(24,max(1,round((b-y)/(r-x)))) if column else 1
        for part in np.array_split(mask,count):
            if .03<part.mean()<.65:
                samples.append(fonts.features(part))
    if not samples or (vertical<5 and slanted<3):
        return False,False
    _,straight,_,variation=np.median(samples,axis=0)
    return (vertical>=5 and (straight<.62 or (variation>.36 and straight<.88)),
            slanted>=3 and straight<.52 and max(angles)-min(angles)>14)


def symbols(text):
    # Equivalent dot glyph in the bundled Korean fonts. Do not edit the response.
    return text.replace('\u30fb','\u00b7')


def resolve(kind,strings):
    # Check the requested family itself, since choose also has a sans fallback.
    for name in FAMILIES[kind]:
        if fonts.choose(name,500,strings)[0]==name:
            return name
    return fonts.SANS


def prepare(pic,rows):
    for a in rows:
        for key in ('_pen','_family','_size_limit','_column_em','_top_aligned'):
            a.pop(key,None)
    legacy=[a for a in rows if a.get('face','auto')=='auto']
    vertical,slanted=fallback(pic,legacy)
    groups=defaultdict(list)
    for i,z in enumerate(rows):
        kind=z.get('face','auto')
        group=z.get('style_group',0)
        if kind=='auto':
            if not (z.get('auto_margin') and z.get('role') in ('title','text') and
                    ((vertical and z.get('vertical')) or (slanted and not z.get('vertical')))):
                continue
            kind='brush' if z.get('role')=='title' else 'pen'
        if kind not in FAMILIES:
            continue
        groups[group or -(i+1),kind,bool(z.get('vertical'))].append(z)
    for (_,kind,column),members in groups.items():
        strings=''.join(symbols(a['ko']) for a in members)
        common=resolve(kind,strings)
        if kind in ('pen','brush'):
            signals=[]
            for a in members[:12]:
                l,t,r,b=a['box']
                if min(b-t,r-l)<9 or (b-t)*(r-l)>500000:continue
                if not re.fullmatch('#[a-fA-F0-9]{6}',a['ink']):continue
                tile=np.asarray(pic.crop(a['box']),dtype=np.int16)
                mask=np.uint8(np.abs(tile-tuple(bytes.fromhex(a['ink'][1:]))).max(2)<65)
                if not .018<mask.mean()<.44:continue
                count=min(32,max(1,round((b-t)/(r-l)))) if column else 1
                for part in np.array_split(mask,count):
                    if .04<part.mean()<.48:signals.append(fonts.features(part))
            if signals:
                signal=np.median(signals,axis=0)
                pressure=[a['pressure'] for a in members if a.get('pressure')]
                if pressure:signal[3]=(signal[3]+np.median(pressure)/100)/2
                if kind=='brush':signal[3]=max(signal[3],.46)
                signal[0]=max(signal[0],.079 if kind=='pen' else .095)
                match,_=fonts.closest(signal,'hand',strings,common)
                if fonts.choose(match,500,strings)[0]==match:common=match
        sizes=[]
        for a in members:
            name=common if common!=fonts.SANS else resolve(kind,symbols(a['ko']))
            a['_family']=name
            a['_pen']=kind in ('pen','brush') and name!=fonts.SANS
            l,t,r,b=a['box']
            count=max(1,len(re.sub(r'\s+','',a['ko'])))
            if column:
                sizes.append(min(r-l,(b-t)/count))
            else:
                sizes.append((b-t)/max(1,len(a['ko'].splitlines())))
        # Limit oversize short lines without forcing an entire paragraph
        # down to the size of one unusually long translation.
        if len(members)>1 and min(sizes)>0:
            cap=max(12,round(np.median(sizes)*(1.25 if column else 1.15)))
            for a in members:
                a['_size_limit']=cap

        if column and kind in ('pen','brush') and len(members)>=3 and min(sizes)>0:
            # Set a common visible glyph height, compensating for the font's internal margins.
            widths=[z['box'][2]-z['box'][0] for z in members]
            tops=[z['box'][1] for z in members]
            width=float(np.median(widths))
            target=min(.69*width,.84*float(np.median(sizes)))
            aligned=np.abs(np.asarray(tops)-np.median(tops))<.62*width
            # Shared color and style do not imply a shared paragraph.
            long_lines=sum(len(''.join(z['ko'].split()))>=6 for z in members)
            if (9<=target<=48 and np.ptp(widths)<.95*width and aligned.mean()>=.7
                    and long_lines>=max(3,.5*len(members))):
                for a in members:
                    if a.get('role')!='text' or not a.get('_pen') or a.get('angle'):continue
                    if abs(a['box'][1]-np.median(tops))>=.62*width:continue
                    a['_column_em']=round(target)
                    a['_top_aligned']=True
    for a in rows:
        em=a.get('em',0)
        x,y,r,b=a['box']
        if 8<=em<=1.45*max(r-x,b-y):
            a['_size_limit']=min(a.get('_size_limit',9999),max(14,round(em*1.26)))
