"""Offline geometric regression checks. No page-specific fixtures or API calls."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw,ImageChops,ImageFont
import api_typeset as ts
import lens,quality,coverage_log,poster_map,quarter_turn,enclosed
import local_finish,free_ink,display_columns,folio,row_delivery

def item(box,src='旅行の案内',target='여행 안내',**kw):
    a=ts.local_region(0,box,src,target,'')
    a.update(ink='#161616',auto_margin=True,bold=True,role='caption')
    a.update(kw)
    return a

class PressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=lens.app()

    def test_turn_back(self):
        im=Image.new('RGB',(310,381),'white')
        q=(33,11,72,331)
        ImageDraw.Draw(im).ellipse(q,fill='#3491cc')
        for k in [-1,1]:
            rotated=quarter_turn.rotate(im,k)
            self.assertEqual(quarter_turn.turn(quarter_turn.turn(q,im.size,k),rotated.size,-k),q)
            self.assertIsNone(ImageChops.difference(im,quarter_turn.rotate(rotated,-k)).getbbox())
            a=item(q,angle=k*90)
            self.assertEqual(quarter_turn.regions_up([a],im.size,k)[0]['angle'],0)
            self.assertEqual(a['angle'],k*90)
            layer=ts.fit_layer(a,39,320)
            self.assertGreater(layer.height,layer.width)
            self.assertLessEqual(layer.height,320)
            self.assertLessEqual(layer.width,39)

    def test_direction_requires_distinct_evidence(self):
        page=Image.new('RGB',(311,380),'white')
        boxes=[(x,4,x+29,353) for x in (1,40,82,130)]
        d=ImageDraw.Draw(page)
        for x,y,r,b in boxes:d.line((x,y,x,b),fill='black',width=3)
        def read(a,lang):
            return ('これは日本語の文章',.99) if a[0].mean()>a[-1].mean() else ('',0)
        for k in [-1,1]:
            im=page if k==1 else page.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            q=boxes if k==1 else [(311-r,y,311-x,b) for x,y,r,b in boxes]
            self.assertEqual(quarter_turn.evidence(im,q,read,lambda:False),k)
        self.assertEqual(quarter_turn.evidence(page,[boxes[0]]*7,read,lambda:False),0)
        self.assertEqual(quarter_turn.evidence(page,[(-900000,0,-899990,412345678)]*8,read,lambda:False),0)
        self.assertEqual(quarter_turn.evidence(page,boxes,lambda *_:('これは日本語の文章',.99),lambda:False),0)

    def test_same_place(self):
        page=Image.new('RGB',(320,360),'white')
        rows=[((14,23,215,85),'新学期','일본어'),((15,26,217,87),'新学朝','일본어'),
              ((14,161,215,223),'新学期','일본어')]
        with patch.object(poster_map,'crop_read',return_value='新学期'):
            self.assertEqual(enclosed.competing(page,rows,None,lambda:False),[rows[0],rows[2]])
        with patch.object(poster_map,'crop_read',return_value=''):
            self.assertEqual(enclosed.competing(page,rows,None,lambda:False),rows)
            from page_evidence import Note
            from ink_lines import InkLine
            views=[(Note(rows[0][0]),'新入社員','일본어'),(InkLine(rows[1][0]),'新人社員','일본어')]
            self.assertEqual(enclosed.competing(page,views,None,lambda:False),views[:1])
            views[1]=(views[1][0],'新人社員募集','일본어')
            self.assertEqual(enclosed.competing(page,views,None,lambda:False),views)

    def test_repeated_print(self):
        pic=Image.new('RGB',(612,500),'#154ba7')
        draw=ImageDraw.Draw(pic)
        rows=[]
        for x in (64,241,435):
            for j in range(4):
                y=70+j*84
                draw.rounded_rectangle((x,y,x+72,y+59),6,fill=(237,135-j*18,61),outline='white',width=5)
            if x!=241:rows.append((poster_map.PrintBox((x,59,x+76,339)),'観光情報','일본어'))
        with patch.object(poster_map,'crop_read',return_value='路線情報'),patch('vision.read',return_value=('',0)):
            found=display_columns.reconcile(pic,rows,None,lambda:False)
        self.assertEqual(len(found),3)
        self.assertEqual(found[-1][1],'路線情報')
        q=found[-1][0]
        rect,tile,mask=display_columns.paint(pic,q,item(q),ts,[])
        self.assertEqual(tile.size,mask.size)
        self.assertTrue(mask.getbbox())
        self.assertIsNotNone(ImageChops.difference(tile,pic.crop(rect)).getbbox())

    def test_join_particle_on_wrap(self):
        import press_type
        def entry(i,q,src,ko):return q,i,item(q,src,ko,role='title',ink='#303040')
        lines=[entry(0,(7,6,370,64),'犬','강아지'),
               entry(1,(13,71,60,123),'も','도'),
               entry(2,(64,69,211,135),'来た','왔다')]
        fit=lambda *args:None
        self.assertEqual(press_type.attach_particles(lines,[(60,72,63,82)],fit),lines)
        joined=press_type.attach_particles(lines,[],fit)
        self.assertEqual([a['ko'] for q,i,a in joined],['강아지도','왔다'])
        self.assertEqual(lines[0][2]['ko'],'강아지')

    def test_illustration_below_text(self):
        pic=Image.new('RGB',(500,300),'white')
        draw=ImageDraw.Draw(pic)
        draw.ellipse((188,159,290,266),outline='black',width=4)
        draw.line((40,138,90,138),'black',3)
        q=(10,10,470,211)
        a=item(q,'空に\n飛ぶ\n鳥の\n絵',role='text')
        mask,short=free_ink.bottom_art(pic,q,a)
        self.assertLess(short[3],159)
        self.assertFalse(mask.getpixel((45,128)))
        self.assertTrue(mask.getpixel((228,150)))

    def test_dark_stock(self):
        import press_ink
        pic=Image.new('RGB',(435,510),'#11121B')
        draw=ImageDraw.Draw(pic)
        for x in range(72,382,80):
            draw.rectangle((x,220,x+23,306),fill='#D59477')
        q=(51,213,389,321)
        a=item(q)
        texture=unittest.mock.Mock()
        texture.apply.side_effect=lambda rect,mask,base:base
        rect,panel,mask,style=press_ink.spot_title(pic,a,[],texture)
        self.assertEqual(style['ink'],'#D59477')
        self.assertIsNone(press_ink.spot_title(pic,a,[(72,220,110,305)],texture))

    def test_button_mark(self):
        import press_ink
        pic=Image.new('RGB',(240,40),'white')
        draw=ImageDraw.Draw(pic)
        draw.line([(220,12),(228,20),(220,28)],fill='black',width=3)
        q=(10,8,233,32)
        panel=Image.new('RGB',pic.size,'white')
        press_ink.restore_chevron(pic,panel,q,'다음으로')
        self.assertEqual(panel.getpixel((226,20)),(0,0,0))
        panel=Image.new('RGB',pic.size,'white')
        panel.putpixel((220,18),(10,10,10))
        saved=panel.copy()
        press_ink.restore_chevron(pic,panel,q,'다음으로')
        self.assertIsNone(ImageChops.difference(saved,panel).getbbox())

    def test_protected(self):
        im=Image.new('RGB',(440,150),'#324251')
        d=ImageDraw.Draw(im)
        d.rectangle((43,43,49,95),fill='red')
        guard=[31,17,64,112]
        a=item((36,31,319,102),ink='#FFFFFF',role='title')
        out,errors=ts.compose(im,[a],[guard])
        self.assertFalse(errors)
        self.assertIsNone(ImageChops.difference(out.crop(guard),im.crop(guard)).getbbox())
        self.assertIsNotNone(ImageChops.difference(out,im).getbbox())

    def test_pending_stays_review(self):
        im=Image.new('RGB',(310,125),'#f0ebde')
        draw=ImageDraw.Draw(im)
        draw.line((50,29,137,29),'#181818',6)
        rows=[((11,9,143,51),'新製品','일본어'),((11,68,143,105),'発売日','일본어')]
        targets=['신제품',row_delivery.Pending(['発売日'])]
        trace,token=coverage_log.start(im)
        try:
            import last_typeset
            fallback=[0,1]
            out=last_typeset.last(im,im.copy(),rows,targets,[0,1],fallback)
            coverage_log.finish(rows,targets,[0,1],fallback,im,out,0)
            self.assertEqual(fallback,[1])
            self.assertEqual(trace['placement_review'],[0])
            self.assertEqual([r['state'] for r in trace['rows']],['review','review'])
            self.assertIsNone(ImageChops.difference(im.crop(rows[1][0]),out.crop(rows[1][0])).getbbox())
        finally:coverage_log.close(token)

    def test_numeric_anchor(self):
        self.assertEqual(quality.numbers('三百二十七周年'),['327'])
        self.assertEqual(quality.numbers('一九八六出版'),['1986'])
        self.assertEqual(quality.numbers('二〇一八年'),['2018'])
        self.assertEqual(quality.numbers('千葉三郎'),[])
        self.assertFalse(row_delivery._usable('没後二百年','사후 20년'))

    def test_unboxed_rule(self):
        pic=Image.new('RGB',(230,270),'#acdff7')
        d=ImageDraw.Draw(pic)
        d.line((0,43,229,43),'black',7)
        d.line((20,108,99,108),'black',4)
        font=ImageFont.truetype('C:/Windows/Fonts/YuGothM.ttc',38)
        for i,ch in enumerate('大雨です'):
            d.text((99,70+45*i),ch,font=font,anchor='mm',fill='black')
        region=item((74,44,125,236),'大雨です','폭우예요',role='effect',vertical=True)
        plan=list(free_ink.floating(pic,[region],[],set()))
        self.assertEqual(len(plan),1)
        _,rect,panel,mask,_,_=plan[0]
        out=pic.copy()
        out.paste(panel,rect,mask)
        for line in [(0,40,230,46),(22,107,91,110)]:
            self.assertIsNone(ImageChops.difference(pic.crop(line),out.crop(line)).getbbox())

    def test_subtitle_band(self):
        pic=Image.new('RGB',(480,140),'#37404a')
        d=ImageDraw.Draw(pic)
        d.text((100,73),'学校の廊下に集まる',font=ImageFont.truetype('C:/Windows/Fonts/YuGothM.ttc',34),anchor='lm',fill='white')
        a=item((91,50,405,104),ink='#ffffff',role='title')
        b=item((100,42,213,59),ink='#414141')
        layout=list(folio.subtitles(pic,[a,b],[],set()))
        self.assertEqual(len(layout),1)
        ids,_,_,labels=layout[0]
        self.assertEqual(ids,{0,1})
        self.assertLess(labels[0][0][3],labels[1][0][1])
        self.assertEqual(list(folio.subtitles(pic,[a,b],[(100,40,145,76)],set())),[])

    def test_column_evidence(self):
        image=Image.new('RGB',(120,250),'#172021')
        d=ImageDraw.Draw(image)
        for x in range(4,120,30):
            for y in range(6,236,30):d.rectangle((x,y,x+13,y+17),fill='white')
        style=item((0,0,120,250),'明日から\n新しい\n学校生活\n始まる','내일부터\n새로운\n학교생활이\n시작된다',ink='#FFFFFF')
        self.assertTrue(folio.measure(image,style,ts.color)['vertical'])
        self.assertFalse(folio.measure(image,dict(style,auto_margin=False),ts.color)['vertical'])

    def test_tinted_interior(self):
        page=Image.new('RGB',(410,296),'#333344')
        d=ImageDraw.Draw(page)
        d.ellipse((90,31,197,243),'#ffd7eb')
        for i,ch in enumerate('明日は晴れ'):
            d.text((142,71+32*i),ch,font=ImageFont.truetype('C:/Windows/Fonts/YuGothM.ttc',25),fill='black',anchor='mm')
        self.assertEqual(len(list(enclosed.gaps(page,[]))),1)
        rows=[((101,53,186,221),'明日は晴れ','일본어')]
        self.assertFalse(list(enclosed.gaps(page,rows)))

    def test_multi_ink(self):
        import multitone
        p=Image.new('RGB',(360,74),'#fffa2c')
        draw=ImageDraw.Draw(p)
        for i in range(5):
            draw.rounded_rectangle((i*72+18,8,i*72+48,62),5,'#102916' if i==2 else '#038549')
        z=item((0,0,360,74),'空には星が','하늘에 별이')
        out=multitone.paint(p,z,ts)
        self.assertIsNotNone(out)
        pixels=np.array(out)
        self.assertGreater((pixels[:,:,1]<57).sum(),120)
        self.assertGreater(((pixels[:,:,1]>88)&(pixels[:,:,0]<50)).sum(),200)

if __name__=='__main__':unittest.main()
