"""Offline checks for both strict layouts, source reconciliation and raster evidence."""
import json, os, sys, unittest
from unittest.mock import patch
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
import numpy as np
import lens,online,api_meter,api_typeset as ts,layout_contract as wire
import layout_proof as proof,source_map,speech_runs,paper_layout
app=lens.app()
page=dict(whole=True,size=(500,200))
row=dict(source='二枚',ko='두 장',box=[20,50,360,250],role='text',align='left',
         vertical=False,angle=0,bold=True,ink='#303030',outline='',emphasis=[],
         face='brush',weight=5,style_group=1,spacing='tight',speech=0,flow='horizontal',
         partial=False,metrics=[125,20,0,55],surface='plain',protect=[],effects=[])


def data(**kwargs):
    return dict(status='completed',output=[dict(type='message',content=[
        dict(type='output_text',text=json.dumps(kwargs))])])


class Layout(unittest.TestCase):
    def test_modes(self):
        pic=Image.new('RGB',page['size'])
        sel=[[5,row['box'],'花','꽃']]
        a,b=[ts.request_plan(pic,'일본어',work,'gpt-6.3-astra','high')[0] for work in (None,sel)]
        self.assertNotIn('Scan each panel',b['instructions'])
        self.assertNotIn('candidates',a['instructions'])
        hints=dict(row,id=5)
        for key in ('source','ko','box'):del hints[key]
        self.assertEqual(set(hints),set(ts.SCHEMA['properties']['regions']['items']['required']))
        self.assertEqual(set(row),set(ts.PAGE_FIELDS))
        item=ts.parse(data(regions=[hints],candidates=[dict(id=5,source='注',box=[30,75,80,182])]),
            dict(whole=False,size=pic.size,targets={5:(10,10,180,50)},strings={5:('花','꽃')}))[0]
        self.assertEqual((item['ko'],item['candidates'][0][1]),('꽃','注'))

    def test_partial_and_geometry(self):
        rows=[dict(row,source=f'{i}枚',ko=f'{i}장') for i in range(175)]
        rows[4]['box']=[5]*4
        result=ts.parse(data(regions=[*rows,None]),page)
        self.assertEqual((len(result),result.skipped),(175,1))
        a=source_map.relocate(Image.new('RGB',page['size']),[result[4]],strict=False,lines=[])[0]
        self.assertTrue(a['unlocated'])
        self.assertEqual(a['ko'],'4장')
        self.assertEqual(len(ts.complete_rows(json.dumps(dict(regions=rows))[:-2])),175)

    def test_overlap(self):
        q=(10,10,120,50)
        a=dict(row,box=q,source='大切なお知らせ')
        self.assertFalse(ts.covered(q,[a],'大切なお知らせです'))
        self.assertFalse(ts.covered(q,[a],'今回'))
        self.assertFalse(ts.covered((10,51,120,91),[a],a['source']))
        self.assertTrue(ts.covered(q,[a],a['source']))

    def test_occurrences(self):
        colors=speech_runs.phrase_colors('꽃 꽃 빛',(0,0,0),
            [('꽃','#ff0000'),('없는 말','#cc3311'),('빛','#0000ff')],None,[2,1,1])
        self.assertEqual(colors,[(0,0,0),(255,0,0),(0,0,255)])
        self.assertTrue(paper_layout.independent([dict(row,speech=1),dict(row,speech=2)],[0,1]))

    def test_width_and_effects(self):
        lines=proof.balance('10월 1일 시작 18:30 ~ 20:30 종료',['日付','時間'])
        self.assertEqual(len(lines),2)
        self.assertTrue(any('18:30 ~ 20:30' in line for line in lines))
        fx=[dict(kind=k,color='#e94a51',amount=10,direction=90) for k in
            ['gradient','curve','taper','shadow','rim','glow']]
        a=ts.parse(data(regions=[dict(row,effects=fx,angle=73)]),page)[0]
        layer=ts.fit_layer(a,110,200)
        self.assertTrue(layer.width<=110 and layer.height<=200 and layer.getbbox())
        self.assertGreater(np.asarray(layer)[:,:,0].max(),160)

    def test_repair_and_guard(self):
        im=Image.new('RGB',(240,84),'white')
        d=ImageDraw.Draw(im)
        d.line((0,48,239,48),fill='black',width=2)
        for x in range(36,185,25):d.rectangle((x,23,x+8,35),fill='black')
        cleaned=im.copy()
        ImageDraw.Draw(cleaned).rectangle((30,15,102,54),fill='white')
        a=dict(row,ink='#000000',box=(20,12,200,58))
        proof.restore(im,cleaned,a,True)
        self.assertEqual(cleaned.getpixel((39,48)),(0,0,0))
        self.assertGreater(min(cleaned.getpixel((138,30))),215)
        self.assertGreater(a['second_mask'],0)
        a.update(guards=[(26,46,192,51)],auto_margin=True)
        stages=[]
        out,issues=ts.compose(im,[a],[],on_background=stages.append)
        self.assertFalse(issues)
        for v in (out,stages[0]):
            self.assertEqual(v.crop(a['guards'][0]).tobytes(),im.crop(a['guards'][0]).tobytes())
        self.assertIn('legibility',a)

    def test_small_name_and_column_group(self):
        tile=Image.new('RGB',(126,24),'white')
        d=ImageDraw.Draw(tile)
        d.rectangle((0,0,108,13),fill='black')
        d.rectangle((6,18,21,23),fill='black')
        self.assertFalse(ts.line_slots(tile,dict(row,ko='한 줄'),(0,0,126,24)))
        im=Image.new('RGB',(250,200),'white')
        d=ImageDraw.Draw(im)
        regions=[]
        for i,c in enumerate(('#202020','#ea1414')):
            x=164-i*60
            for y in range(46,159,25):d.rectangle((x,y,x+14,y+16),fill=c)
            regions.append(dict(row,box=(x-5,40,x+24,168),source='見本',ko='예시',speech=2,
                                auto_margin=True,flow='columns',ink=c,role='dialogue'))
        groups=list(paper_layout.utterances(im,regions,[],ts.fit_layer))
        self.assertEqual(groups[0].members,[0,1])
        regions[1]['speech']=3
        self.assertFalse(list(paper_layout.utterances(im,regions,[],ts.fit_layer)))

    def test_identity(self):
        rows=[(None,'原文','ja')]*3
        def fake(key,body,estimate,parse,prices):
            return parse(data(lines=[dict(id=2,ko='끝'),dict(id=0,ko='첫째')])),{}
        with patch.object(api_meter,'post',side_effect=fake):
            self.assertEqual(online.request(rows,'unused','gpt-4.1-mini')[0],['첫째',None,'끝'])
        a=dict(row,source='10枚',ko='2장')
        wire.verify(a,{'枚':'매'})
        self.assertEqual(set(a['warnings']),{'숫자와 수량 대조','사전 표기 대조'})
        years=dict(row,source='二十一年',ko='21년')
        wire.verify(years,{})
        self.assertFalse(years.get('warnings'))


if __name__=='__main__':unittest.main()
