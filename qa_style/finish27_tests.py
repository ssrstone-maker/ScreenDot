"""Different locations, names, image dimensions and manual exclusions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from unittest.mock import patch
from PIL import Image,ImageDraw
import name_restore,line_cleanup
assert name_restore.reading('いしい たろう')=='이시이 타로'
assert name_restore.improve('注文書番号2025','주문서 번호 2025',{}) is None
with patch.object(name_restore,'people',return_value={'高木太郎':'たかぎ たろう'}):
    assert name_restore.improve('高木太郎監督作品','다른 이름 감독 작품',{}).endswith('타로 감독 작품')
    assert name_restore.improve('高木太郎','이름',{}) is None
    assert name_restore.improve('高木太郎監督作品','다른 이름 감독 작품',{'高木太郎':'고객 지정'}) is None
    for x,y in [(22,20),(220,196),(116,45)]:
        pic=Image.new('RGB',(600,300),'#425582')
        q=(x,y,x+220,y+39)
        rows=[(q,'高木太郎監督作品','일본어')]
        for needs,other in [([],None),([0],(x+115,y,x+200,y+38)),([0],None)]:
            tr=['잘못된 이름']
            events=[]
            data=rows[:]
            if other:
                data.append((other,'ABC123','영어'))
                tr.append('ABC123')
            out=line_cleanup.apply(pic,pic,data,tr,needs,[],[],None,{},lambda **d:events.append(d))
            if needs and not other:
                assert tr[0].endswith('타로 감독 작품') and len(events)==1 and out is not pic
                assert out.getpixel((x-1,y))==pic.getpixel((x-1,y))
            else:assert tr[0]=='잘못된 이름' and out is pic
print('PASS person reading, title roles, custom terms, adjacent text, manual selection, bounds')
