"""Second OCR pass for fragmented small print and decorative punctuation."""
from difflib import SequenceMatcher
import re
import quality

def _compact(s):
    return re.sub(r'[\s☆★·・]','',quality.norm(s))

def review(pic,rows,progress):
    import local_engine,ink_lines,vision
    visual=getattr(progress,'precise',False) and local_engine.pen_available()
    result=[]
    budget=8
    def read(box):
        nonlocal budget
        if not visual or budget<=0:return []
        budget-=1
        progress('작은 인쇄 문구와 기호 다시 읽는 중…')
        try:return ink_lines._visual(pic.crop(box),progress)
        except RuntimeError:return []
    for box,s,lang in rows:
        logo=getattr(box,'logo',None)
        if lang=='일본어' and getattr(box,'kind',None)=='title' and getattr(logo,'prefix_box',None) and not logo.prefix:
            if not visual:
                import numpy as np,print_regions
                x,y,r,b=logo.parts[0]
                l,t,z,d=logo.prefix_box
                band=np.asarray(pic.crop((x,max(y,t-1),x+round((r-x)*(logo.split or .5)),logo.parts[-1][1])))
                if band.size:
                    hint=logo.prefix_box
                    print_regions._heading(logo,band,print_regions.backdrop(band),vision.read,vision.vertical)
                    logo.prefix_box=hint
                    if logo.prefix:result.append([vision.Caption(logo,'prefix'),logo.prefix,lang])
            # Confirm the main line first. Isolated tiny crops lose context.
            lines=read(box)
            if len(lines)>=2 and _compact(lines[1])==_compact(s):
                top=''.join(lines[0].split())
                x,y,r,b=logo.prefix_box
                if re.fullmatch('[一-鿿ぁ-ヺ]{2,14}',top) and .5<=(r-x)/((b-y)*len(top))<=4:
                    logo.prefix=top
                    result.append([vision.Caption(logo,'prefix'),top,lang])
                    s=lines[1]
        # Reconcile mixed script with the original pixels before validating
        # quantities. Never rewrite a code merely because it looks like a word.
        if (lang=='일본어' and re.search('[ぁ-ヺ一-鿿]',s) and quality.has_latin(s)
            and box[2]-box[0]>1.6*(box[3]-box[1]) and not getattr(box,'caption',False)):
            import source_guard,numpy as np
            words=source_guard.anchors(np.asarray(pic.crop(box)))
            lines=read(box)
            if not lines and words and len(words)==len(quality.literals(s)):
                runs=iter(words)
                guess=source_guard.TOKEN.sub(lambda m:next(runs)[2] if quality.has_latin(m[0]) else m[0],s) if not re.search('://|@',s) else s
                if quality.same_mixed_line(s,guess,True):s=guess
            if len(lines)==1:
                confirmed=quality.literals(lines[0])==[w for _,_,w in words]
                unchanged=(quality.literals(s)==quality.literals(lines[0]))
                if ((confirmed or unchanged) and quality.same_mixed_line(s,lines[0],confirmed)
                        or (unchanged and quality.numbers(s)==quality.numbers(lines[0])
                            and quality.important(s)==quality.important(lines[0])
                            and re.search('[ぁ-ヺ一-鿿]',lines[0])
                            and SequenceMatcher(None,_compact(s),_compact(lines[0])).ratio()>=.72)):
                    s=lines[0]
        elif (lang=='일본어' and not getattr(box,'caption',False) and
            (type(box)==tuple or getattr(box,'poster',False)) and not quality.important(s) and
            4<=len(s)<=96 and box[2]-box[0]>2*(box[3]-box[1]) and
            re.search('[ぁ-ヺ一-鿿]',s) and
            re.search(r'^[×&%*]|[×&%*]$|^[\[【「].*[\]】」]|日\([月火水木金土日]\)\s*\d',quality.norm(s))):
            lines=read(box)
            if len(lines)==1:
                t=lines[0]
                if (quality.numbers(s)==quality.numbers(t) and quality.important(t)==quality.important(s)
                    and SequenceMatcher(None,_compact(s),_compact(t)).ratio()>=.72
                    and re.search('[ぁ-ヺ一-鿿]',t)):
                    s=t
        result.append([box,s,lang])
    return result
