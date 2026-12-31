"""Reconcile a full OCR line and a second read of some of the same glyphs."""
import re
import unicodedata

_BRACKETS=str.maketrans({**dict.fromkeys('【〔〖〘〚［','['),**dict.fromkeys('】〕〗〙〛］',']')})

def _plain(s):
    return ''.join(unicodedata.normalize('NFKC',s).casefold().split()).translate(_BRACKETS)

def _row(box):
    # Region masks, decorative marks, and distinct readings (e.g. a ruby
    # annotation) require the layout pass that owns their pixels.
    return (type(box)==tuple or getattr(box,'solid_label',False)
            or getattr(box,'subtitle',False) or getattr(box,'printed',False)
            or getattr(box,'event_line',False)) and not getattr(box,'caption',False)

def _matches(rect,part,whole,source,spaces):
    x,y,r,b=rect
    l,t,u,d=whole
    w,h=r-x,b-y
    width,height=u-l,d-t
    if h<=0 or height<=0 or w<h or width<height:return False
    if min(h,height)<.64*max(h,height) or abs((y+b)-(t+d))>.38*max(h,height):return False
    if min(u,r)-max(x,l)<.91*w:return False
    # Position the recognized fragment along the entire run. Latin type is
    # narrower than CJK in most interfaces, and the detector adds padding.
    def advance(line):
        return sum(.55 if unicodedata.east_asian_width(c) in ('Na','H','N') else 1 for c in line)
    unit=width/advance(source)
    if abs(advance(part)*unit-w)>max(.68*h,.36*w):return False
    start=source.find(part)
    while start>=0:
        stop=start+len(part)
        if not (start not in spaces and re.search(r'[a-z0-9]$',source[:start]) and re.match('[a-z0-9]',part)
                or stop not in spaces and re.search('[a-z0-9]$',part) and re.match('[a-z0-9]',source[stop:])):
            center=l+unit*(advance(source[:start])+advance(part)*.5)
            if abs((x+r)/2-center)<=max(.48*h,.06*width):return True
        start=source.find(part,start+1)
    return False

def duplicates(rows,translations=None):
    """Map redundant row indices to their full line, regardless of scan order."""
    reads=[]
    for i,(box,s,lang) in enumerate(rows):
        if not s or not _row(box):continue
        if translations is not None and (not translations[i] or translations[i]==s):continue
        source=_plain(s)
        if not source:continue
        reads.append((i,box,source,lang))
    # Same text elsewhere on the page is independent. Keep a larger reading
    # only if it contains the shorter reading at the same physical position.
    reads.sort(key=lambda row:(-len(row[2]),row[0]))
    omitted={}
    for k,(i,whole,source,lang) in enumerate(reads):
        if i in omitted:continue
        spaces=set()
        advance=0
        for word in rows[i][1].split():
            advance+=len(_plain(word))
            spaces.add(advance)
        for j,rect,part,language in reads[k+1:]:
            if j in omitted or language!=lang:continue
            # A clipped right bracket can appear as a digit at the end of
            # the shorter detection. Only accept a documented closing mark
            # at this exact run boundary, never remove a number on its own.
            if (part not in source and part.endswith('1') and len(part)>=3
                    and re.search('[ぁ-ヿ一-鿿]',part) and part[:-1]+']' in source):
                part=part[:-1]+']'
            if part not in source:continue
            if len(part)<2 and part!=source:continue
            if translations is not None and _plain(translations[j]) not in _plain(translations[i]):continue
            if _matches(rect,part,whole,source,spaces):omitted[j]=i
    return omitted

def unique_rows(rows):
    repeated=duplicates(rows)
    return [row for i,row in enumerate(rows) if i not in repeated] if repeated else rows
