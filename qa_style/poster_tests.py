"""Synthetic geometry and adversarial model output. No sample-specific strings."""
from pathlib import Path
from unittest.mock import patch
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
import numpy as np
import poster_map as mapping, poster_ink as ink
import coverage_log, page_flow

progress=lambda s:None
box=mapping.PrintBox
rows=[(box((20,10,112,34)),'出口','일본어'),
      (box((160,10,242,34)),'入口','일본어'),
      (box((260,10,345,34)),'出口','일본어')]
pic=Image.new('RGB',(360,80),'white')
for q,_,_ in rows:
    for x in range(q[0]+8,q[2]-8,11):
        ImageDraw.Draw(pic).rectangle((x,15,x+5,30),fill=(24,92,155))

def receive(raw, expected):
    with patch.object(mapping.local_engine,'chat',return_value=raw),patch('context_ko.translate',return_value=['재시도']) as retry:
        result=mapping.translate(rows,progress,{})
        assert result==expected,result
        assert retry.call_count==expected.count('재시도')
receive('{"2 出口":"출구","0 出口":"출구","1 入口":"입구"}',['출구','입구','출구'])
receive('{"2 出口":"출구","0 入口":"입구","1 入口":"入口"}',['재시도','재시도','출구'])
receive('{"2 出口":"출구","1 入口":"입구","0 出口":"문","0 出口":"창"}',['재시도','입구','출구'])
receive('["출구","입구","출구"]',['재시도']*3)
assert not list(mapping.parse('[{"bbox_2d":[0,1,1002,90],"text":"住所"}]',pic.size))
assert not list(mapping.parse('[{"bbox_2d":[50,60,20,90],"text":"住所"}]',pic.size))
numrow=[(box((90,10,190,45)),'巻まで','일본어')]
mapping.contextualize(pic,numrow,[((12,11,88,44),'18',.98)])
assert mapping.counters(numrow[0][0],'巻まで')=='권까지'
assert mapping.counters(rows[0][0],'巻まで') is None
# An erroneously short visual box cannot cut off an independently read column.
cvpic=Image.new('RGB',(300,400),'white')
evidence=[((40,20,73,360),'登山口までの道',.96)]
raw=json.dumps([dict(text=evidence[0][1],bbox_2d=[130,50,244,410])])
assert mapping.resolve(cvpic,evidence,raw)[0][0]==evidence[0][0]
assert not mapping.resolve(cvpic,evidence,'[]')
trace,token=coverage_log.start(pic)
try:
    active=['출구','','출구']
    with patch('surface.neural',side_effect=AssertionError('flat background')):
        result,lower=page_flow.render(pic,rows,active,active,[0,2],1,None,0,True,False,False,{},progress,trace,lambda:[0,2])
    assert not lower and result.size==pic.size
    assert np.array_equal(np.asarray(result)[:,120:255],np.asarray(pic)[:,120:255])
    assert np.array_equal(np.asarray(result)[39:],np.asarray(pic)[39:])
    for i in (0,2):
        a=np.asarray(result.crop(rows[i][0]))
        assert np.any((a[:,:,0]<60)&(a[:,:,2]>120))
        assert not np.array_equal(a,np.asarray(pic.crop(rows[i][0])))
finally:coverage_log.close(token)
print('PASS source keys, missing responses, duplicates, bounds, counters, columns, exclusions, repeated labels and ink')

import print_terms
different=[(box((5,10,80,50)),s,'일본어') for s in ['第27巻発売','全巻無料!', '12話まで','試し読み増量中','女性部門第2位','全話無料','第9章公開']]
values=['기존']*len(different)
print_terms.polish(different,values,list(range(len(values))),{'全話無料':'사용자용어'})
assert values==['기존','전권 무료!','12화까지','미리보기 분량 확대 중','여성 부문 2위','기존','제9장 공개'],values
with patch.object(print_terms,'readings',return_value={('family','白川'):'しらかわ',('company','光文社'):'こうぶんしゃ'}):
    assert print_terms.credit('白川ミナ')=='시라카와 미나'
    assert print_terms.credit('光文社')=='코분샤'
    assert print_terms.credit('白川の作品です') is None
print('PASS publishing grammar, custom overrides and independent credit readings')

tile=np.zeros((100,300,3),np.uint8)+240
for y in range(9,91):
    for x in range(15,280,34):
        tile[y,x:x+24]=(int(190-1.75*y),80,245)
ramp=ink.gradient(tile,np.array([170,80,245]))
assert ramp is not None and ramp[10,0]-ramp[90,0]>90
assert not ink.colored_mask(tile,ramp)[:,298:].any()
assert ink.gradient(np.full_like(tile,80),np.array([90,90,90])) is None
narrow=box((0,0,92,160),[(0,0,28,130),(33,0,61,160),(65,0,92,150)])
rgb=np.full((160,92,3),255,np.uint8)
for j,(x,y,r,b) in enumerate(narrow.parts):
    rgb[5:125,x+3:r-3]=[(25,110,231),(221,24,16),(12,99,40)][j]
multi=ink.vertical_columns(narrow,rgb,'지난 주말의 바닷가 여행 사진',None)
assert multi and multi.size==(92,160)
assert all(np.any(np.asarray(multi)[:,x:r,3]) for x,_,r,_ in narrow.parts)
upright=[((210,10,250,270),'世界の風景',.9),((159,10,199,270),'写真展示会',.9)]
raw=json.dumps([dict(bbox_2d=[680,10,845,680],text=t) for _,t,_ in upright])
assert {s for q,s,l in mapping.resolve(cvpic,upright,raw)}=={t for _,t,_ in upright}
print('PASS gradients, multicolour columns and misaligned parallel detections')

sample=[(box((135,12,163,172)),'練習が終わった その後','일본어')]
evidence=[((108,13,133,113),'abc',.45)]
expanded=mapping.complete_columns(sample,evidence)
assert expanded[0][0]==(108,12,163,172)
assert mapping.complete_columns(sample,[(evidence[0][0],'ABC',.99)])==sample
assert mapping.complete_columns(sample+[(box(evidence[0][0]),'午後','일본어')],evidence)[0]==sample[0]
noise=np.random.default_rng(22)
binary=noise.integers(0,2,(6,6,1),dtype=np.uint8)
swatch=np.where(binary>0,[120,50,58],[251,213,203]).astype('uint8')
a=np.tile(swatch,(32,28,1))
tone=ink.halftone(a,(33,20,75,158),np.zeros(a.shape[:2]))
assert tone is not None and np.array_equal(tone,a[20:158,33:75])
assert ink.halftone(noise.integers(0,255,a.shape,dtype=np.uint8),(33,20,75,158),np.zeros(a.shape[:2])) is None
trace={'candidates':[dict(source=word,box=(108,8,160,32),stages=['ground'],confidence=.99) for word in ('350','ExampleShop')]}
result=ink.render(pic,rows,['출구','입구','출구'],None,progress,trace,[])
assert np.array_equal(np.asarray(result)[8:32,108:160],np.asarray(pic)[8:32,108:160])
print('PASS continuation ownership, screen frequency and excluded numeric/Latin pixels')

import print_geometry as geometry
# A misplaced visual estimate must not overrule a clear neighbouring group.
nearby=Image.new('RGB',(300,200),'white')
testdraw=ImageDraw.Draw(nearby)
for y in [52,87]:
    for x in range(88,114,7):
        testdraw.rectangle((x,y,x+2,y+23),fill=0)
det=[((84,49,116,80),'本',.89),((85,81,118,113),'棚',.92)]
pair=[(box((119,30,159,66)),'本棚','일본어')]
assert mapping.realign(nearby,pair,det)[0][0]==(84,49,118,113)
assert mapping.realign(nearby,pair+[(box(det[0][0]),'本','일본어')],det)[0]==pair[0]
multi=[(box((10,8,75,175)),'私の好きな 花束','일본어')]
tail=[((20,165,52,252),'花束',.91)]
assert mapping.complete_columns(multi,tail)[0][0].continuation==tail[0][0]
assert geometry.number_prefix((10,8,253,80),'120冊','120권',[
    {'box':(11,10,116,78),'source':'120','stages':['ground'],'confidence':.97}])==(116,'권')
swatch=np.full((42,255,3),248,'uint8')
swatch[4:39,6:119]=(240,25,40)
swatch[4:39,122:246]=(22,95,230)
assert len(geometry.bands(swatch))==2
assert geometry.bands(swatch[:,:120]) is None
stagger=np.full((270,120,3),12,'uint8')
for x,start in [(68,10),(10,76)]:
    for j in range(start,225,55):
        stagger[j:j+45,x+6:x+10]=(65,195,240)
        stagger[j+15:j+21,x:x+35]=(65,195,240)
tracks=box((0,0,120,270),[(64,5,115,112),(62,115,116,262),(3,73,57,260)])
erase,run=geometry.columns(stagger,tracks,np.array([65,195,240]),np.zeros(3),'우리의 여름날',None,ink.lettering_layer)
assert not erase[:60,:55].any() and not np.asarray(run)[:60,:55,3].any()
assert np.asarray(run)[:60,65:,3].any()
print('PASS physical tracks, ink bands, vertical tails, numeric prefix and stray box repair')
sign=np.zeros((60,300,3),'uint8')
sign[10:50,12:166:11]=245
sign[15:44,214:282]=245
sign[20:39,224:270:2]=0
inverse=geometry.plain_runs(sign,'春の新刊案内','봄 신간 안내',np.array([245]*3),np.zeros(3),None,ink.lettering_layer)
assert inverse and inverse[1].getpixel((215,16))[0]==245
stripe=np.zeros((38,228,3),'uint8')
for x in (2,18,34,50,110,126,146,166):
    stripe[2:36,x:x+10]=250
stripe[10:28,70:95]=250
date=geometry.plain_runs(stripe,'6/19(金)18時から','6/19(금)18시부터',np.array([250]*3),np.zeros(3),None,ink.lettering_layer)
assert date is not None
for start,end in date[2]:
    assert not date[0][:,start:end].any() and not np.asarray(date[1])[:,start:end,3].any()
assert geometry.plain_runs(stripe,'6/19(金)18時から','6/19(금)20시부터',np.array([250]*3),np.zeros(3),None,ink.lettering_layer) is None
print('PASS reversed tag and unchanged numeric spans in mixed date lines')

import print_accents as acc
paper=np.full((78,370,3),249,'uint8')
for x in range(10,320,50):
    paper[10:65,x:x+9]=[178,29,99]
paper[25:38,34:41]=[14,31,81]
clean,smooth=acc.refine(paper,np.array([178,29,99]),np.array([249]*3),None,np.ones((78,370),'uint8'),False)
assert smooth and clean[34,12] and not clean[34,37] and clean.mean()<.37
strip=np.full((150,28,3),[244,245,98],'uint8')
for y in range(4,146,30):
    strip[y:y+18,6:18]=[214,34,20] if y==4 else [1,1,1]
mask,run=acc.ribbon(strip,'가나다라마',None,ink.lettering_layer)
rgba=np.array(run)
assert np.count_nonzero((rgba[:,:,0]>145)&(rgba[:,:,1]<90)&(rgba[:,:,3]>128))>5 and mask[10,9]
assert acc.ribbon(np.full_like(strip,80),'열차표',None,ink.lettering_layer) is None
print('PASS selective ink erasure, protected artwork and vertical accent color')

page=np.full((400,180,3),255,'uint8')
for j in range(6):
    x,y=50+6*j,48+45*j
    page[y:y+33,x:x+22]=[30,164,202]
page[:,132:138]=[30,164,202]
rect,mask,run=acc.column(page,(42,40,106,320),'새로운출발',None,ink.lettering_layer,[])
l,t,r,b=rect
assert r<=132 and mask.shape==(b-t,r-l) and run.size==(r-l,b-t)
yy,xx=np.where(np.array(run)[:,:,3]>128)
assert xx[yy<yy.mean()].mean()+7<xx[yy>yy.mean()].mean()
assert acc.column(page,(20,20,152,75),'새로운출발',None,ink.lettering_layer,[]) is None
print('PASS diagonal ink track without adjacent ruling')

for axis in [0,1]:
    sheet=np.full((160,240,3),255,'uint8')
    if axis:
        rects=[(10,15,170,57),(10,45,170,85)]
        sheet[45:53,10:112]=0
    else:
        rects=[(10,10,118,50),(106,10,210,50)]
        sheet[10:34,106:114]=0
    first,second=ink.separate(rects,sheet)
    assert first[axis+2]==second[axis]
    assert rects[1][axis]+8<=second[axis]<rects[0][axis+2]
    for item,orig in zip((first,second),rects):
        assert item[1-axis::2]==list(orig[1-axis::2])
print('PASS ink-free split stays inside overlap on both axes')

# Preserve separately detected speech adjacent to a long strap.
pic=Image.new('RGB',(700,300),'white')
lines=[(mapping.PrintBox((10,190,560,220)),'今日の予定','일본어'),
       (mapping.PrintBox((559,190,598,232)),'下へ','일본어')]
assert len(mapping.combine(pic,lines))==2
assert mapping.segments("「小さな物語 3 周年展」が開幕!")==('「','小さな物語','3 周年展','」','が開幕!')
assert mapping.segments("単行本 2 巻")==None
assert mapping.match((550,201,630,210),'©出版社・書名',(420,200,545,211),'C出阪社ほか')>0
assert mapping.match((550,201,630,210),'©出版社・書名',(420,150,545,161),'C出阪社ほか')==0
print("PASS dialogue/advert separation, anniversary title segmentation and credit baselines")

from ink_tracks import marker
from ink_relief import fine_print,solid_column,neon
from ink_transfer import keyed
blank=np.full((180,270,3),240,'uint8')
assert not fine_print(blank,[],[],[],None,ink.lettering_layer)
assert marker(blank,(10,15,240,144),'가나다 라마바',None,ink.lettering_layer) is None
assert solid_column(blank[:130,:40],'제목',None,ink.lettering_layer) is None
assert neon(blank[:80,:170],'제목',None,ink.lettering_layer) is None
assert keyed(blank[:32],'案内','안내',None,ink.lettering_layer) is None
print("PASS no special rendering on unmarked paper")

from ink_relief import deadline
from ink_tracks import taper
from ink_badges import medallion,curved
from ink_glow import lettering as glow
strip=np.full((24,285,3),245,'uint8')
for col in range(5,285,15):
    strip[4:21,col:col+7]=18
mask,run,_=deadline(strip,'2026/12/15 13:15まで','2026/12/15 13:15까지',None,ink.lettering_layer)
assert not mask[:,:232].any() and not np.array(run)[:,:232,3].any()
assert deadline(strip,'2026/12/15 13:15まで','2026/12/15 18:15까지',None,ink.lettering_layer) is None
assert mask[:,255:].any()
print('PASS a deadline preserves the original numerals only when they agree')

sheet=np.full((144,240,3),255,'uint8')
for y in range(36,94):
    x=130-round(.25*(y-36))
    sheet[y,x:x+17]=0
sheet[39:55,109:114]=0
sheet[66:80,109:114]=0
copy=sheet.copy()
found=taper(sheet,(103,36,125,94),'등장',None,ink.lettering_layer)
assert found
(l,t,r,b),mask,run=found
for y in range(36,94):
    x=130-round(.25*(y-36))
    assert not mask[y-t,x-l:x-l+17].any()
    assert not np.array(run)[y-t,x-l:x-l+17,3].any()
assert np.array_equal(sheet,copy)
assert taper(blank,(103,36,125,94),'등장',None,ink.lettering_layer) is None
assert glow(blank,'검사',None,ink.lettering_layer) is None
assert curved(blank,'제목',None,ink.lettering_layer) is None
assert medallion(blank,(10,30,260,105),'제목과 설명',None,ink.lettering_layer) is None
print('PASS slanted border and blank colour gates')
