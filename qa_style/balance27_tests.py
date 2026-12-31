"""Independent synthetic tests for conflicting observations on neighbouring lines."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from PIL import Image,ImageDraw
import phrase_balance as pb
import coverage_log as log
pic=Image.new('RGB',(500,420),'white')
draw=ImageDraw.Draw(pic)
def observation(q,s,*stages):
    return {'box':q,'source':s,'stages':list(stages)}
def run(rows,obs,terms=None):
    with_state,token=log.start(pic)
    try:return [t for q,t,l in pb.refine(pic,[[q,s,'일본어'] for q,s in rows],obs,terms or {})]
    finally:log.close(token)
a=(55,150,155,195)
b=(161,150,235,195)
c=(55,150,235,195)
d=(55,260,155,305)
one=(71,150,116,195)
draw.ellipse((80,160,107,182),fill='black')
assert run([], [observation(one,'雲','ground')])==[]
assert run([], [observation(one,'雲','ground','layout')])==['雲']
assert run([(a,'高速道路'),(b,'道路')],[observation(c,'高速道路','block')])==['高速道路']
assert run([(a,'高速道路'),(d,'道路')],[observation(c,'高速道路','block')])==['高速道路','道路']
assert run([(a,'高速道路'),(b,'道路')],[])==['高速道路','道路']
assert run([(a,'S2名')],[observation(a,'52名','layout')])==['S2名']
assert run([(a,'S2名')],[observation(a,'52名','layout','check5')])==['52名']
assert run([(a,'S2名')],[observation(a,'52名','layout','check5')],{'S2名':'특수 표기'})==['S2名']
assert run([(a,'MiniShopで')],[observation(a,'MiniSh0pで','layout','check5')])==['MiniShopで']
assert run([(a,'おめでとう'),(d,'おめでとう')],[])==['おめでとう','おめでとう']
assert run([(a,'おめでとう'),(a,'おめでとう')],[])==['おめでとう']
print('PASS single glyph agreement, conflict, suffix, protected strings, custom term, independent repetitions')
