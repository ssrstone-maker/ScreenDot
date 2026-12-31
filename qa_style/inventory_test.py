"""No credentials, API or example files required."""
import os,sys,json,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['QT_QPA_PLATFORM']='offscreen'
import numpy as np
from PIL import Image,ImageDraw
import api_typeset as ts,api_composite as editor,page_inventory as inv
import type_candidates as types, repair_candidates as repair
import lens, vision
from PySide6.QtWidgets import QWidget,QComboBox
app=lens.app()

def reading(q=(10,10,100,45)):
    return dict(box=q,id=1,text='東京駅',alt='東京駅',agreed=True,votes=3)

class Inventory(unittest.TestCase):
    def test_worker(self):
        w=QWidget()
        w.lang=QComboBox()
        w.lang.addItem('일본어')
        with patch('pathlib.Path.exists',return_value=True),patch.object(inv,'scan',return_value=[reading()]) as scan:
            self.assertEqual(editor.preflight(w,Image.new('RGB',(90,90)))[0],[reading()])
            self.assertEqual(scan.call_count,1)

    def test_separation(self):
        pic=Image.new('RGB',(250,120))
        body,size,detail,fees=ts.request_plan(pic,'일본어',None,'gpt-6.3-astra','high')
        cost=fees['total']
        z=reading()
        self.assertEqual(inv.attach(body,pic.size,[z],fees),1)
        self.assertGreater(fees['total'],cost)
        self.assertNotIn('東京駅',body['instructions'])
        payload=ts.payload(pic,body,size,detail)
        self.assertNotIn('_inventory',payload)
        self.assertIn('東京駅',payload['input'][0]['content'][1]['text'])
        self.assertEqual(payload['text']['format']['name'],'page_v3')
        self.assertNotIn('refs',ts.PAGE_FIELDS)
        other=ts.request_plan(pic,'일본어',[[0,[],'花','꽃']],'gpt-6.3-astra','high')[0]
        self.assertEqual(inv.attach(other,pic.size,[z],fees),0)
        item=dict(source=z['text'],ko='도쿄역',box=[50,100,360,300],refs=[1,1,5,-1])
        response=dict(status='completed',output=[dict(type='message',content=[
            dict(type='output_text',text=json.dumps(dict(regions=[item])))])])
        result=ts.parse(response,dict(whole=True,size=pic.size,inventory=[z]))
        self.assertEqual(result[0]['refs'],[1])

    def test_repeated_occurrence(self):
        pic=Image.new('RGB',(310,100),'white')
        ImageDraw.Draw(pic).ellipse((170,17,230,35),fill='black')
        z=reading((150,10,250,48))
        row=dict(source=z['text'],box=(10,10,100,48))
        self.assertEqual(len(inv.reconcile(pic,[z],[row],lambda:False)),1)
        conflict=dict(z,alt='同名駅',agreed=False)
        self.assertFalse(inv.reconcile(pic,[conflict],[row],lambda:False))
        self.assertTrue(conflict['unresolved'])
        self.assertFalse(inv.review_remaining([conflict],[dict(row,box=z['box'])]))

    def test_cover_tiles(self):
        for w,h in [(250,60),(1800,3120),(520,8000),(2000,900)]:
            coverage=np.zeros((h,w),bool)
            for l,t,r,b in inv.tiles(w,h):coverage[t:b,l:r]=True
            self.assertTrue(coverage.all())

    def test_ink_retry(self):
        original=np.full((48,100,3),248,np.uint8)
        original[6:20,13:18]=0
        original[11:21,50:54]=0
        original[5:10,80:85]=0
        clean=original.copy()
        clean[6:20,13:18]=248
        ink=original[:,:,0]==0
        a=dict(box=(0,0,100,48))
        repair.retry(original,clean,ink,np.zeros_like(ink),a,[(78,0,92,14)])
        self.assertGreater(clean[14,52,0],210)
        self.assertEqual(clean[6,81,0],0)

    def test_curve(self):
        im=Image.new('RGB',(155,155),'white')
        ImageDraw.Draw(im).arc((40,-15,315,180),130,230,fill='black',width=3)
        clean=im.copy()
        ImageDraw.Draw(clean).rectangle((28,50,66,104),fill='white')
        row=dict(role='effect',box=(35,30,110,122))
        before=np.count_nonzero(np.asarray(clean)!=np.asarray(im))
        repair.crossing(im,clean,row,[row])
        self.assertLess(np.count_nonzero(np.asarray(clean)!=np.asarray(im)),before)

    def test_korean_breaks(self):
        font=ts.face(28,True)
        s='동료와 출발한다고!?'
        self.assertIsNone(types.lines(s,font,font.getlength('출발한다고')-2))
        self.assertEqual(types.lines(s,font,font.getlength('출발한다고!?')+1),s.split())
        compound='국제우편물센터에'
        parts=types.lines(compound,font,font.getlength('우편물센터')+1)
        self.assertEqual(''.join(parts),compound)
        self.assertTrue(all(len(v)>1 for v in parts))

    def test_zoom_request(self):
        import base64,io
        im=Image.new('RGB',(800,600),'white')
        z=reading((130,80,235,96))
        lines=[dict(z,id=i+1,box=(130,80+i*23,235,96+i*23)) for i in range(5)]
        for effort in ('medium','high'):
            body,size,detail,cost=ts.request_plan(im,'일본어',None,'gpt-6.3-astra',effort)
            before=cost['image']
            inv.attach(body,size,lines,cost)
            views=body.get('_views',[])
            self.assertEqual(len(views),int(effort=='high'))
            data=ts.payload(im,body,size,detail)
            self.assertNotIn('_views',data)
            images=[v for v in data['input'][0]['content'] if v['type']=='input_image']
            self.assertEqual(len(images),1+len(views))
            for (x,y,r,b),item in zip(views,images[1:]):
                tile=Image.open(io.BytesIO(base64.b64decode(item['image_url'].split(',')[1])))
                self.assertEqual(tile.size,((r-x)*2,(b-y)*2))
                before+=((tile.width+31)//32)*((tile.height+31)//32)
            self.assertEqual(before,cost['image'])
            self.assertEqual(cost['total'],cost['text']+before+cost['out'])

    def test_edge_hints(self):
        boxes=[dict(reading(q),agreed=False) for q in [(0,0,100,12),(700,590,800,600)]]
        views=inv.closeups((800,600),boxes)
        self.assertEqual(len(views),2)
        for row in boxes:
            self.assertTrue(any(inv.overlap(q,row['box'])==inv.area(row['box']) for q in views))
        self.assertFalse(inv.closeups((120,80),boxes[:1]))

    def test_keyline(self):
        bg=(47,92,142)
        im=Image.new('RGB',(150,80),bg)
        ImageDraw.Draw(im).rectangle((20,15,129,60),fill='white')
        page=Image.new('RGB',im.size,bg)
        d=ImageDraw.Draw(page)
        d.rectangle((18,22,19,49),fill='white')
        d.rectangle((130,22,131,49),fill='white')
        d.line((40,0,40,15),fill='white')
        a=dict(box=(20,15,130,61),role='title',auto_margin=True,outline='#FFFFFF',
               fx={'gradient':['#88ccff',80,90],'rim':['#2f5c8e',5,0]})
        repair.keyline_fragments(im,page,a,[(130,10,138,60)])
        self.assertEqual(page.getpixel((18,30)),bg)
        self.assertEqual(page.getpixel((130,30)),(255,255,255))
        self.assertEqual(page.getpixel((40,14)),(255,255,255))

    def test_pen_preserves_art(self):
        im=Image.new('RGB',(100,80),(145,140,124))
        draw=ImageDraw.Draw(im)
        for x in range(20,80,15):
            draw.rectangle((x,20,x+8,43),fill=(180,60,55),outline=(40,20,20),width=2)
        draw.line((0,58,99,58),fill=(180,60,55),width=4)
        style=dict(box=(13,12,85,52),auto_margin=True,face='pen',surface='art',em=22)
        q,out,mask=repair.colored_pen(im,style,(0,0,100,75),(180,60,55),(40,20,20))
        self.assertEqual(mask.getpixel((24,32)),255)
        self.assertEqual(mask.getpixel((24,58)),0)
        self.assertEqual(im.getpixel((24,58)),out.getpixel((24,58)))

    def test_flat_paper_preserves_neighbor(self):
        raw=np.full((50,60,3),240,np.uint8)
        raw[12:32,22:32]=42
        clean=np.full_like(raw,240)
        clean[12:32,22:32]=226
        a=dict(box=(0,0,60,50),auto_margin=True,surface='plain')
        ink=raw[:,:,0]==42
        repair.faint_fringe(raw,clean,ink,np.zeros_like(ink),a,[(27,10,43,47)])
        self.assertEqual(clean[20,23,0],240)
        self.assertEqual(clean[20,28,0],226)

    def test_clipped_ink(self):
        im=Image.new('RGB',(250,100),'white')
        d=ImageDraw.Draw(im)
        for x in (27,60,90,120,150):
            d.rectangle((x,34,x+12,57),fill='red')
        d.line((180,0,180,100),fill='black',width=2)
        page=im.copy()
        ImageDraw.Draw(page).rectangle((32,25,179,65),fill='white')
        style=dict(role='title',surface='plain',ink='#ff0000',box=(32,25,179,65),
                   source='日本語',auto_margin=True)
        protected=page.copy()
        repair.clipped_edges(im,protected,style,[(27,32,30,64)])
        self.assertEqual(protected.getpixel((28,40)),(255,0,0))
        repair.clipped_edges(im,page,style,[])
        self.assertEqual(page.getpixel((28,40)),(255,255,255))
        self.assertEqual(page.getpixel((180,40)),(0,0,0))

    def test_badge_context(self):
        import decorated_stock as stock
        im=Image.new('RGB',(160,120),(180,130,250))
        d=ImageDraw.Draw(im)
        d.ellipse((56,35,104,85),fill='white',outline=(60,30,125),width=5)
        a=dict(role='title',ink='#FFFFFF',outline='#3C1E7D',box=(60,40,100,80),ko='가')
        q,style=stock.badge_context(im,a,[])
        self.assertEqual(style['ink'],'#b482fa')
        self.assertIsNone(stock.badge_context(im,a,[(50,35,59,75)]))

    def test_angled_white_field(self):
        im=Image.new('RGB',(260,130),'white')
        ImageDraw.Draw(im).rectangle((65,36,105,54),fill='black')
        page=Image.new('RGB',im.size,'white')
        ImageDraw.Draw(page).rectangle((62,38,107,51),fill='red')
        row=dict(role='text',angle=-8,auto_margin=True,ink='#000000',
                 surface='plain',outline='#FFFFFF',box=(20,20,221,66))
        other=dict(row,box=(50,65,220,110),ink='#FF0000')
        repair.paper_spill(im,page,row,[row,other],[(65,36,68,54)])
        self.assertEqual(page.getpixel((83,42)),(255,255,255))
        self.assertEqual(page.getpixel((66,42)),(255,0,0))

    def test_sign_angle_and_border(self):
        import paper_layout,letter_pass
        im=Image.new('RGB',(160,220),'#223344')
        draw=ImageDraw.Draw(im)
        draw.polygon([(79,30),(121,40),(86,190),(44,180)],fill='white')
        for x,y in [(92,60),(81,102),(72,142)]:draw.rectangle((x,y,x+7,y+12),fill='black')
        row=dict(vertical=True,auto_margin=True,role='caption',surface='plain',source='日本語',
                 box=(49,34,115,187),ink='#000000',angle=0)
        render=letter_pass.LetterPass(lambda a,w,h: Image.new('RGBA',(9,75),'black'))
        patch,=paper_layout.enclosed_labels(im,[row],[],set(),render)
        clean=im.copy()
        render.restore(im,clean,patch.rect,patch.tile,patch.mask,1)
        self.assertEqual(clean.getpixel((95,65)),(255,255,255))
        self.assertEqual(clean.getpixel((53,50)),im.getpixel((53,50)))
        self.assertEqual(list(paper_layout.enclosed_labels(im,[row],[(60,50,85,100)],set(),render)),[])

    def test_no_model(self):
        with patch.object(inv,'NDL',Path(__file__).with_suffix('.none')):
            self.assertEqual(inv.handwriting(np.zeros((16,16,3)),vision),'')
if __name__=='__main__':unittest.main()
