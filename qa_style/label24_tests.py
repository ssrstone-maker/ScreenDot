"""Independent labels, geometry reversals, evidence conflicts and rendered-pixel checks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import layout_consensus as lc, context_ko, composite, completion

JA='일본어'
def labels(color,unit,word,head,dx):
    pic=Image.new('RGB',(640,440),color)
    pen=ImageDraw.Draw(pic)
    font=ImageFont.truetype('C:/Windows/Fonts/YuGothB.ttc',47)
    def draw(x,y,s):
        q=pen.textbbox((x,y),s,font=font,anchor='mt')
        pen.text((x,y),s,font=font,fill='white',anchor='mt',stroke_width=1)
        return (q[0]-4,q[1]-4,q[2]+4,q[3]+4),s
    a,t=draw(dx,55,unit)
    b,u=draw(dx,134,word)
    c,v=draw(445,139,head)
    d,z=draw(385,235,'春の大感謝祭')
    both=(min(a[0],b[0]),a[1],max(a[2],b[2]),b[3])
    merged=[(both,t+u),(c,v),(d,z)]
    split=[(a,t),(b,u),(c,v),(d,z)]
    rows=[[(b[0]-10,b[1]-24,b[2]+10,b[3]+18),u,JA],[(200,106,612,325),z,JA]]
    for page,peer in ((merged,split),(split,merged),(merged[::-1],split[::-1])):
        result=lc.reconcile(pic,rows,page,peer)
        assert sorted(t for _,t,_ in result)==sorted([t,u,v,z]),result
        assert lc.reconcile(pic,result,page,peer)==result
        for box,s,l in result:
            if s==z:continue
            assert getattr(box,'local_ink',False),(s,box)
            x,y,r,bottom=box
            mask=np.asarray(pic)[y:bottom,x:r].min(2)>215
            assert np.all(box.alpha[mask]),(s,box)
        values=['번역' if s!=z else '' for _,s,_ in result]
        for scale in (1,2):
            im=composite.render(pic,result,values,1,scale=scale)
            before=np.asarray(pic.resize(im.size,Image.Resampling.LANCZOS))
            diff=(np.abs(np.asarray(im).astype(int)-before)>15).any(2)
            for box,s,l in result:
                if s==z:continue
                x,y,r,bottom=[p*scale for p in box]
                assert diff[y:bottom,x:r].sum()>150*scale
                diff[y:bottom,x:r]=False
            assert not diff.any()
    import re
    digits,suffix=re.fullmatch(r'(\d+)(.+)',unit).groups()
    middle=(a[0]+a[2])//2
    fragmented=[((a[0],a[1],middle,a[3]),digits),((middle+2,a[1],a[2],a[3]),suffix),*split[1:]]
    for first,second in [(merged,fragmented),(fragmented,merged)]:
        recovered=lc.reconcile(pic,rows,first,second)
        assert sorted(t for _,t,_ in recovered)==sorted([t,u,v,z]),recovered
    # A mismatching digit in the second reading cannot corroborate a quantity.
    bad=[(a,'999時間'),*split[1:]]
    assert not any(s==unit for _,s,_ in lc.reconcile(pic,rows,merged,bad))
    assert lc.reconcile(pic,rows,[],split)==rows
    assert lc.reconcile(pic,rows,merged,[])==rows
    assert any(s==unit+word for _,s,_ in lc.reconcile(pic,[[b,u,JA]],merged,merged))
    foreign=[[a,'Open', '영어'],[b,u,JA]]
    assert not any(s==unit for _,s,_ in lc.reconcile(pic,foreign,merged,split))
    print('PASS',unit,word,head)

if __name__=='__main__':
    labels((195,43,65),'48時間','特別','新作',110)
    labels((24,80,173),'15日間','配信','先行',132)
    labels((14,156,97),'３週間','限定','公開',96)
    # One oversized column must not block a second, independently read column.
    page=[((222,16,252,213),'入場無料'),((189,58,219,216),'予約優先')]
    rows=[[(187,14,254,218),'入浴です',JA],[(189,58,219,216),'予約優先',JA]]
    got=lc.reconcile(Image.new('RGB',(300,300)),rows,page,page)
    assert [s for _,s,_ in got]==['入場無料','予約優先']
    assert got[0][0][0]>=got[1][0][2]
    for s,k in [('全巻半額','전권 반값'),('全6話一挙公開','전 6편 일괄 공개'),
                ('４８時間限定！','48시간 한정!'),('10日間無料','10일간 무료'),
                ('4/7 18:45まで','4/7 18:45까지'),('8月6日(土)午後1時30分から予約開始！','8월 6일(토) 오후 1시 30분부터 예약 시작!'),
                ('全商品対象','모든 상품 대상'),('次巻の試し読み','다음 권 미리보기')]:
        assert context_ko._offer(s)==k,(s,context_ko._offer(s))
        assert completion.acceptable(s,k,JA),s
    for s in ['無料で読めます','全員集合','3月35日','9月9日28:67','時間がない','120円','最近の電話']:
        assert context_ko._offer(s) is None,s
    print('PASS dates, units, quantifiers, negative controls')
