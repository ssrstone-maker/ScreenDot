"""Offline checks for multi-ink balloons and mixed-colour OCR lines."""
import os, sys, json
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
import numpy as np
import lens,api_typeset as ts,source_map,speech_runs
app=lens.app()

def parse(extra):
    row=dict(source='赤青黒文字例',ko='빨강 파랑 검정',box=[200,200,800,800],
             ink='#101010',outline='',vertical=False,bold=True,align='center',
             angle=0,role='dialogue',**extra)
    text=json.dumps(dict(regions=[row]))
    data=dict(status='completed',output=[dict(type='message',content=[dict(type='output_text',text=text)])])
    return ts.parse(data,dict(whole=True,size=(320,240)))[0]

emphasis=[dict(text='빨강',ink='#DD1414'),dict(text='파랑',ink='#1438DB')]
a=parse(dict(emphasis=emphasis))
assert 'emphasis' not in parse({})
assert not parse(dict(emphasis=[dict(text='잘못된 색',ink='#?#')]))['emphasis']
assert not speech_runs.phrase_colors('수정함',(0,0,0),a['emphasis'])
assert speech_runs.phrase_colors(a['ko'],(0,0,0),a['emphasis'])==[(221,20,20)]*2+[(20,56,219)]*2+[(0,0,0)]*2

for width in (270,320):
    pic=Image.new('RGB',(width,240),'#afbbcc')
    d=ImageDraw.Draw(pic)
    d.rectangle((18,15,width-18,225),outline='#151515',width=4,fill='white')
    for x,c in zip([width-75,width//2-12,46],['#dd1414','#1438db','#101010']):
        for y in (55,112,160):
            d.rectangle((x,y,x+25,y+25),fill=c)
    for old in (True,False):
        # The OCR box misses the entire outermost column.
        row=dict(parse({}) if old else a,box=(40,48,width-96,192),reidentified=True)
        bg=[]
        rendered,issues=ts.compose(pic,[row],[],on_background=bg.append)
        assert not issues
        assert bg[0].crop((25,25,width-25,218)).getextrema()==((255,255),)*3
        assert pic.crop((0,0,24,240)).tobytes()==bg[0].crop((0,0,24,240)).tobytes()
        pixels=np.asarray(rendered)[25:218,25:width-25].astype(int)
        for color in [(221,20,20),(20,56,219),(16,16,16)]:
            assert (np.max(abs(pixels-color),axis=2)<25).sum()>15,(old,color)
    # Protect another region in the same field.
    import paper_layout
    assert not list(paper_layout.inset_copy(np.asarray(pic),[row],[(40,50,71,93)],ts.fit_layer))

pic=Image.new('RGB',(420,180),'white')
pen=ImageDraw.Draw(pic)
for start,c in [(40,'black'),(146,'red'),(252,'black')]:
    for x in range(start,start+92,18):
        pen.rectangle((x,53,x+13,80),fill=c)
lines=[((39,52,248,82),['黒文字原稿強調文字']),((252,52,356,82),['黒文章末尾'])]
entries=[dict(ts.local_region(i,None,src,'번역문',''),role='caption',ink=c)
         for i,(src,c) in enumerate([('黒文字原稿','#000000'),('強調文字','#FF0000'),('黒文章末尾','#000000')])]
rr=source_map.relocate(pic,entries,lines=lines)
assert all(z['box'][2]>0 for z in rr),rr
assert rr[0]['box'][2]<=rr[1]['box'][0] and rr[1]['box'][2]<=rr[2]['box'][0]
print('PASS speech colors, clean plate, protected border, phrase matching and joined captions')


# Remnants crossing a shared seam must be cleared, unlike a continuous rule.
import stroke_restore
orig=Image.new('RGB',(110,100),'#80d687')
d=ImageDraw.Draw(orig)
d.line((35,0,35,99),fill='black',width=2)
for y in (27,47,67):
    d.rectangle((45,y,52,y+5),fill='black')
clean=orig.copy()
pen=ImageDraw.Draw(clean)
for y in (27,47,67):
    pen.rectangle((45,y,51,y+5),fill='#80d687')
pair=[dict(role='effect',reidentified=True,vertical=True,ink='#111111',box=q)
      for q in [(52,20,77,80),(30,20,52,80)]]
stroke_restore.clean_seams(orig,clean,pair)
assert clean.crop((45,20,57,80)).getextrema()[1][0]>170
assert clean.crop((35,0,37,100)).tobytes()==orig.crop((35,0,37,100)).tobytes()
print('PASS residual strokes and intact rule')


# A tiny amount of black must not suppress the actual red copy.
pic=Image.new('RGB',(300,220),'#708090')
d=ImageDraw.Draw(pic)
d.rectangle((15,16,285,205),outline='black',width=4,fill='white')
for x in (60,130,200):
    for y in (48,94,137):
        d.rectangle((x,y,x+25,y+26),fill='#dd1414')
d.rectangle((51,55,54,61),fill='black')
part=dict(a,box=(110,39,236,172),reidentified=True)
plate=[]
out,issues=ts.compose(pic,[part],[],on_background=plate.append)
assert not issues and plate[0].crop((25,25,255,185)).getextrema()==((255,255),)*3

import column_flow, decorated_stock
entries=[dict(role='title',source='確認文字列試験',angle=0,vertical=False)]
found={}
column_flow.recover(pic,entries,[((15,30,210,57),['確文試験'])],found)
assert found=={0:(15,30,210,57)}
found={}
column_flow.recover(pic,entries,[((15,30,210,57),['確文試験']),((15,80,210,107),['確文試験'])],found)
assert not found
columns=[]
pic=Image.new('RGB',(280,320),'white')
d=ImageDraw.Draw(pic)
for i in range(4):
    x=40+45*i
    for y in range(30,250,20):
        d.rectangle((x,y,x+10,y+12),fill='black')
    columns.append(dict(role='text',vertical=True,angle=0,box=(x,20,x+25,270)))
found={0:(40,20,108,275),1:columns[1]['box']}
column_flow.select(pic,columns,found)
assert found=={1:columns[1]['box']}
# Empty boxes produced by a failed fresh localisation must not reach the renderer.
style=dict(a,role='title',box=(0,0,0,0),ink='#AA55BB',outline='#440077')
assert not decorated_stock.medallion(pic,style,ts.fit_layer)
# Protect a rule and an adjacent icon, repair sparse pen lettering on toned paper.
pic=Image.new('RGB',(225,110),'#b5b5ac')
d=ImageDraw.Draw(pic)
d.line((8,38,220,38),fill='black',width=2)
for x in range(54,170,14):
    d.rectangle((x,45,x+4,62),fill='#292326')
style=dict(a,role='text',box=(50,40,175,67),ink='#292326',outline='',auto_margin=True,emphasis=[])
import letter_pass
renderer=letter_pass.LetterPass(ts.fit_layer)
assert not decorated_stock.wash(pic,style,renderer,None,[(60,40,90,69)])
q,clean=decorated_stock.wash(pic,style,renderer,None,[])
target=pic.copy()
target.paste(clean,q)
assert target.crop((0,38,225,40)).tobytes()==pic.crop((0,38,225,40)).tobytes()
assert target.crop((50,45,170,63)).getextrema()[0][0]>140
print('PASS accents, isolated and ambiguous headings, column ownership, textured lettering')


# Handwritten ink can touch an object that extends far beyond the columns.
pic=Image.new('RGB',(300,230),'#fafafa')
d=ImageDraw.Draw(pic)
columns=[]
for index in range(5):
    x=25+index*38
    for y in range(28,165,23):
        d.rectangle((x,y,x+11,y+14),fill='#272727')
    columns.append(dict(style,vertical=True,ko='세로',box=(x-2,25,x+18,184)))
d.line((155,180,255,180),fill='#333333',width=3)
panels=list(column_flow.columns(pic,columns,set(),[],letter_pass.LetterPass(ts.fit_layer)))
assert len(panels)==5
for patch in panels:
    x,y,r,b=patch.rect
    dst=pic.copy()
    dst.paste(patch.tile,patch.rect)
    assert dst.crop((155,179,255,182)).tobytes()==pic.crop((155,179,255,182)).tobytes()
    assert dst.getpixel((30+38*patch.members[0],30))[0]>220

# Check repeated outlined effects without a prior local OCR match.
import pigment_rows
pic=Image.new('RGB',(320,180),'#a0b0d0')
d=ImageDraw.Draw(pic)
rows=[]
for x in (80,195):
    for y in (55,83,111):
        d.rectangle((x-5,y-5,x+25,y+22),fill='white')
        d.rectangle((x-3,y-3,x+23,y+20),fill='#702293')
        d.rectangle((x,y,x+20,y+17),fill='#ffff52')
    rows.append(dict(style,box=(x-6,49,x+27,138),vertical=True,role='effect',ink='#FFFF00',
                     outline='#702293',ko='효과'))
panels=list(pigment_rows.effects(pic,rows,set(),[],letter_pass.LetterPass(ts.fit_layer),None))
assert len(panels)==1 and panels[0].members==[0,1]
pixels=np.asarray(panels[0].tile)
assert not ((pixels[:,:,0]>240)&(pixels[:,:,1]>240)&(pixels[:,:,2]<130)).any()
print('PASS continuous illustration and grouped outlined effects')


# A change in substrate must not split one inscription. Preserve adjacent art.
pic=Image.new('RGB',(160,220),'#fffdb0')
d=ImageDraw.Draw(pic)
d.polygon([(0,95),(159,166),(159,219),(0,219)],fill='#ffea57')
d.line((126,0,159,62),fill='black',width=5)
for k in range(6):
    d.rectangle((25+11*k,22+30*k,43+11*k,43+30*k),fill='black')
row=dict(rows[0],box=(0,0,155,220),ink='#000000',outline='')
patch,=pigment_rows.slanted_pen(pic,[row],set(),[],letter_pass.LetterPass(ts.fit_layer))
assert patch.tile.crop((20,16,110,207)).getextrema()[0][0]>210
assert patch.tile.crop((120,0,155,79)).tobytes()==pic.crop((120,0,155,79)).tobytes()
print('PASS sloped lettering across light fields')
