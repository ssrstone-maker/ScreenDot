"""Offline checks for full-page structured outputs, metering and partial recovery."""
import json,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
import numpy as np
import fine_stock,paper_layout
import api_meter as meter,api_typeset as ts

row=dict(source='小さな文字',ko='작은 글자',box=[20,50,360,250],role='text',
         align='left',vertical=False,angle=0,bold=True,ink='#303030',outline='',emphasis=[])
page=dict(whole=True,size=(500,200))

def response(text,reason=None):
    return dict(status='incomplete' if reason else 'completed',
                incomplete_details=dict(reason=reason),
                usage=dict(input_tokens=800,output_tokens=25000),
                output=[dict(type='message',content=[dict(type='output_text',text=text)])])

class Coverage(unittest.TestCase):
    def test_vertical_fragment_versus_independent_text(self):
        a=dict(row,role='dialogue',box=(20,7,62,143),source='おはようございます。元気ですか')
        fragment=(52,10,74,142)
        self.assertIs(ts.dialogue_column(fragment,'おはよおございます',[a]),a)
        self.assertIsNone(ts.dialogue_column(fragment,'またあとでね',[a]))
        self.assertIsNone(ts.dialogue_column((74,10,98,142),'おはようございます',[a]))
        self.assertIsNone(ts.dialogue_column(fragment,'おはようございます',[dict(a,role='caption')]))

    def test_coloured_dialogue_guard(self):
        pic=Image.new('RGB',(250,260),'navy')
        pen=ImageDraw.Draw(pic)
        pen.ellipse((40,25,212,233),fill='yellow')
        for x in (75,100,125,150,175):
            for y in range(74,190,25):
                pen.rectangle((x,y,x+6,y+12),fill='red' if x>100 else 'black')
        a=dict(row,role='dialogue',ink='#FF0000',box=(71,69,187,192),auto_margin=True)
        def patch_for(protect):
            return list(paper_layout.inset_copy(np.asarray(pic),[a],protect,
                        lambda style,w,h:Image.new('RGBA',(10,12),'red')))
        self.assertFalse(patch_for([(60,70,90,90)]))
        patch,=patch_for([])
        self.assertEqual(patch.mask.getpixel((0,0)),0)
        self.assertEqual(patch.tile.getpixel((75-40,74-25)),(255,255,0))

    def test_outlined_ink(self):
        tile=Image.new('RGB',(160,420),'#145599')
        draw=ImageDraw.Draw(tile)
        for y in (5,145,285):
            draw.rectangle((25,y,125,y+125),fill='white')
            for d in range(y+6,y+119):
                draw.line((32,d,118,d),fill=(245,190-d//3,95))
        style=dict(row,role='title',vertical=True,auto_margin=True)
        def clean(pic):return fine_stock.outlined_column(pic,style,(245,120,95),(255,255,255))
        self.assertIsNone(clean(Image.new('RGB',tile.size,'white')))
        self.assertEqual(clean(tile).getpixel((60,95)),tile.getpixel((0,0)))
        self.assertGreater(np.ptp(style['inner_ramp'][:,0,1]),75)

    def test_typography(self):
        import api_faces,lettering
        picture=Image.new('RGB',page['size'],'white')
        hints=dict(face='pen',style_group=2,spacing='loose',weight=5)
        model='gpt-6.3-astra'
        for work in (None,[[4,row['box'],row['source'],row['ko']]]):
            body=ts.request_plan(picture,'일본어',work,model,'high')[0]
            spec=body['text']['format']['schema']['properties']['regions']['items']
            for key in hints:
                self.assertIn(key,spec['required'])
                self.assertIn(key,body['instructions'])
        typed=dict(row,**hints)
        second=dict(typed,box=[400,50,800,260],ko='한글・필기')
        def parse(*items):
            return ts.parse(response(json.dumps(dict(regions=items))),page)
        result=parse(typed,second)
        api_faces.prepare(picture,result)
        self.assertEqual(result[0]['_family'],result[1]['_family'])
        self.assertEqual(result[0]['_size_limit'],result[1]['_size_limit'])
        self.assertTrue(all(a['_pen'] for a in result))
        self.assertNotIn('_family',parse(row)[0])
        with patch.object(lettering,'face',wraps=lettering.face) as rendered:
            for a in result:
                ts.fit_layer(a,160,42)
            self.assertGreater(rendered.call_count,0)
            self.assertEqual({call.args[1][0] for call in rendered.call_args_list},{result[0]['_family']})
        self.assertEqual(second['ko'],result[1]['ko'])
        for field in (dict(face='no-such-font'),dict(style_group=-1),dict(weight=10)):
            corrected=parse(dict(typed,**field))[0]
            self.assertIn('스타일 기본값 사용',corrected['warnings'])
            self.assertEqual(corrected['ko'],typed['ko'])
        partial=dict(typed,id=4,left=1,top=2,right=3,bottom=4)
        del partial['box'],partial['emphasis']
        plan=dict(whole=False,size=page['size'],targets={4:(23,13,124,69)},strings={4:('私','저')})
        parsed=ts.parse(response(json.dumps(dict(regions=[partial]))),plan)
        self.assertEqual(parsed[0]['face'],'pen')
        self.assertEqual(parsed[0]['box'],plan['targets'][4])
        self.assertEqual(parsed[0]['ko'],'저')

    def test_pen_clearance(self):
        import column_flow
        layer=Image.new('RGBA',(14,65),'black')
        panel=np.ones((72,22),np.uint8)
        panel[66:,:]=0
        x,y=column_flow.fit_clear(layer,panel)
        self.assertTrue(panel[y:y+65,x:x+14].all())
        self.assertIsNone(column_flow.fit_clear(layer,np.zeros_like(panel)))

    def test_schema_and_limits(self):
        pic=Image.new('RGB',page['size'])
        for model in ts.MODELS:
            for effort in ts.efforts(model):
                body=ts.request_plan(pic,'일본어',None,model,effort)[0]
                higher=model=='gpt-6.3-astra' and effort in ('max','xhigh')
                self.assertEqual(body['max_output_tokens'],25000 if higher else 16000)
                self.assertFalse(body['store'])
                spec=body['text']['format']['schema']['properties']['regions']['items']
                self.assertEqual(set(spec['required']),set(row)|{'style_group','weight','face','spacing','surface','effects','metrics','flow','partial','speech','protect'})
        body=ts.request_plan(pic,'일본어',[[1,row['box'],'原稿','원고']],model,'max')[0]
        self.assertEqual(body['text']['format']['schema'],ts.SCHEMA)
        self.assertEqual(body['max_output_tokens'],25000)

    def test_bad_box_does_not_discard_other_occurrences(self):
        data=response(json.dumps(dict(regions=[row,dict(row,box=[3,3,3,6]),
                        dict(row,source=''),dict(row,box=[420,50,760,250])])))
        result=ts.parse(data,page)
        self.assertEqual([a['id'] for a in result],[0,1,3])
        self.assertEqual([a['box'] for a in result],[(10,10,180,50),(0,0,0,0),(210,10,380,50)])
        self.assertEqual(result.skipped,1)
        self.assertTrue(result[1]['unlocated'])

    def test_connection_loss(self):
        with TemporaryDirectory() as td,patch.object(meter,'DB',Path(td)/'m.db'),patch.object(meter.http.client,'HTTPSConnection') as client:
            client.return_value.getresponse.side_effect=TimeoutError()
            with self.assertRaises(meter.ImageConnectionLost) as lost:
                meter.post('sk-'+'mock',dict(model='gpt-6.3-astra',max_output_tokens=25000),
                           meter.counts(100,0,2000),None,whole=True,vision=('500x200','original'))
            self.assertEqual(client.return_value.request.call_count,1)
            self.assertEqual(client.call_args.kwargs['timeout'],600)
            self.assertIsNone(lost.exception.receipt['used'])
            self.assertIsNone(meter.records()[0]['cost'])

    def test_cutoff_receipt(self):
        text='{"regions": [ '+json.dumps(dict(row,source='}, {"regions":[...'))+', '+json.dumps(row)+', {"ko":"비'
        with TemporaryDirectory() as td,patch.object(meter,'DB',Path(td)/'m.db'),patch.object(meter.http.client,'HTTPSConnection') as client:
            resp=client.return_value.getresponse.return_value
            resp.status=200
            resp.read.return_value=json.dumps(response(text,'max_output_tokens')).encode()
            result,receipt=meter.post('sk-'+'mock',dict(model='gpt-6.3-astra'),meter.counts(100,0,2000),
                            lambda data:ts.parse(data,page),whole=True,vision=('500x200','original'))
            self.assertEqual(len(result),2)
            self.assertEqual(client.return_value.request.call_count,1)
            record=meter.records()[0]
            self.assertEqual(record['returned'],2)
            self.assertEqual(record['status'],'출력 한도 도달 / 일부 응답 복구')
            self.assertGreater(record['cost'],0)
        for data in (response(text),response(text,'content_filter'),response('{"regions":[{','max_output_tokens')):
            with self.assertRaises(ValueError):ts.parse(data,page)
        with self.assertRaises(ValueError):ts.parse(response(text,'max_output_tokens'),dict(whole=False))

if __name__=='__main__':unittest.main()
