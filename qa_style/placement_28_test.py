"""Offline layout and read-consensus tests on generated paper and ornaments."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
import fine_stock,illustrated_rows,print_gaps as gaps
import api_typeset as ts
import lens

class InkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=lens.app()

    def test_table_rule(self):
        pic=Image.new('RGB',(455,72),'#eeeadd')
        d=ImageDraw.Draw(pic)
        for i in range(18,438,13):
            d.rectangle((i,22,i+6,39),fill='black')
        a=dict(auto_margin=True,role='caption')
        r=(12,17,441,47)
        self.assertEqual(fine_stock.rule_bounds(pic,r,a),r)
        d.line((3,47,444,44),fill='#464646',width=2)
        b=fine_stock.rule_bounds(pic,r,a)[3]
        self.assertTrue(40<=b<=44)
        self.assertEqual(fine_stock.rule_bounds(pic,r,dict(a,angle=4)),r)

    def test_monochrome_stock(self):
        src=Image.new('RGB',(445,32),'#ffffff')
        d=ImageDraw.Draw(src)
        for i in range(6,427,17):d.rectangle((i,4,i+7,24),fill='#cd0c21')
        a=dict(auto_margin=True,role='caption')
        clean=fine_stock.single_pigment(src,a,(205,12,33))
        self.assertTrue(np.all(np.asarray(clean)==255))
        d.line((0,30,444,30),fill='#cd0c21')
        self.assertIsNone(fine_stock.single_pigment(src,a,(205,12,33)))

    def test_gradient(self):
        dark=np.full((100,90,3),255,np.uint8)
        dark[6:94,16:72]=np.linspace((118,21,18),(17,11,123),88)[:,None]
        a=dict(role='title',auto_margin=True)
        clean=fine_stock.gradient_title(Image.fromarray(dark),a)
        self.assertIsNotNone(clean)
        self.assertLess(np.mean(np.asarray(clean)<245),.01)
        self.assertGreater(int(a['tone_ramp'][10,0,0])-int(a['tone_ramp'][90,0,0]),70)
        dark[43:70,16:72]=[0,215,0]
        self.assertIsNone(fine_stock.gradient_title(Image.fromarray(dark),a))

    def test_coloured_discs(self):
        pic=Image.new('RGB',(254,115),'white')
        d=ImageDraw.Draw(pic)
        for i in (51,127,203):
            d.ellipse((i-35,22,i+35,92),fill='#ffdb03')
            d.rectangle((i-8,39,i+8,75),fill='black')
        a=ts.local_region(0,(16,21,239,93),'三文字','세 글자','')
        a.update(auto_margin=True,angle=0,vertical=False,outline='')
        rect,bg,mask,labels=illustrated_rows.medallions(pic,a,ts.fit_layer)
        self.assertEqual([z['ko'] for z in labels],list('세글자'))
        self.assertEqual(bg.getpixel((51-rect[0],57-rect[1])),(255,219,3))
        self.assertFalse(mask.getpixel((89-rect[0],57-rect[1])))
        self.assertIsNone(illustrated_rows.medallions(pic,dict(a,source='文字'),ts.fit_layer))

    def test_matching_tail_requires_joint_read(self):
        import enclosed
        art=Image.new('RGB',(200,240),'white')
        d=ImageDraw.Draw(art)
        for x in [35,75,115]:
            for y in [30,66,102]:
                d.rectangle((x,y,x+19,y+21),outline='black',width=3)
        pair=[((70,24,145,180),'明日の朝出かけよう','일본어'),((28,24,66,135),'けよう','일본어')]
        with patch.object(gaps,'confirm_kana',side_effect=['明日の朝出か','けよう','明日の朝出かけよう']):
            self.assertEqual(len(enclosed.adjoining(art,pair,lambda:False)),1)
        with patch.object(gaps,'confirm_kana',side_effect=['明日の朝出か','けよう','明日の朝出かけようけよう']):
            self.assertEqual(enclosed.adjoining(art,pair,lambda:False),pair)

    def test_repeated_aligned_marks(self):
        art=Image.new('RGB',(210,120),'white')
        d=ImageDraw.Draw(art)
        for x in [50,90]:
            for y in [40,57]:
                d.rectangle((x,y,x+9,y+9),outline='black',width=2)
            for j in [11,15]:d.rectangle((x+j,37,x+j+1,39),fill='black')
        pair=[((44,32,72,75),'ぷ','일본어'),((84,32,112,75),'ぷ','일본어')]
        with patch.object(gaps,'confirm_kana',side_effect=['ポン','ポン']):
            fixed=gaps.repeated_marks(art,pair,lambda:False)
            self.assertEqual([a[1] for a in fixed],['ポン','ポン'])
        with patch.object(gaps,'confirm_kana',side_effect=['ポン','パン']):
            self.assertEqual(gaps.repeated_marks(art,pair,lambda:False),pair)

    def test_two_dimensional_print(self):
        import nested_ink
        yy,xx=np.indices((220,391))
        band=((yy+abs(xx%35-17))%28)<14
        raw=np.where(band[:,:,None],[210,52,171],[38,102,220]).astype('uint8')
        q=(5,76,386,134)
        bad=raw.copy()
        bad[76:134,5:386]=0
        self.assertIsNone(nested_ink.repeating_paper(Image.fromarray(bad),q))
        bad[76:134,5:386:4]=raw[76:134,5:386:4]
        r,field=nested_ink.repeating_paper(Image.fromarray(bad),q)
        self.assertLess(np.abs(field.astype(float)-raw[r[1]:r[3],r[0]:r[2]]).mean(),1.0)
        self.assertIsNone(nested_ink.repeating_paper(Image.new('RGB',(391,220),'red'),q))

    def test_reconnect_requires_reading_both_ends(self):
        from poster_map import PrintBox
        rows=[(PrintBox((12,20,172,38)),'見出しと文','일본어'),
              (PrintBox((88,23,245,43)),'本日発売予約受付','일본어'),
              (PrintBox((20,41,104,59)),'本日発売','일본어')]
        pair=[(20,41,104,59),(118,41,196,59)]
        img=Image.new('RGB',(300,100),'white')
        def vote(pic,q,pad=0):
            return [({pair[0]:'本日発売',pair[1]:'予約受付'}.get(q,'本日発売予約受付'),.95)]
        with patch.object(gaps,'read_pair',side_effect=vote):
            self.assertEqual(len(gaps.reconnect(rows,pair,img,lambda:False)),2)
            self.assertEqual(gaps.reconnect(rows,pair[:1],img,lambda:False),rows)

    def test_shaded_columns(self):
        tile=Image.new('RGB',(48,380),'white')
        d=ImageDraw.Draw(tile)
        for y in range(10,361,41):
            d.rectangle((9,y,37,y+27),outline='#533344',width=6)
            d.rectangle((7,y-3,35,y+24),outline='#dd7aad',width=4)
        a=dict(auto_margin=True,vertical=True,angle=0,outline='')
        self.assertIsNone(fine_stock.shaded_title(tile,dict(a,auto_margin=False),(221,122,173)))
        clean=fine_stock.shaded_title(tile,a,(221,122,173))
        self.assertEqual(clean.getextrema(),((255,255),)*3)
        self.assertTrue(a['outline'])

    def test_untranslated_strip(self):
        tile=Image.new('RGB',(162,132),'#ffc384')
        d=ImageDraw.Draw(tile)
        for x in (10,102):
            d.rectangle((x,25,x+46,94),outline='#151511',width=7)
        d.line((81,12,81,110),fill='#120c11',width=2)
        a=dict(auto_margin=True,vertical=True,angle=0,role='logo',ko='공 연')
        q=(0,0,*tile.size)
        self.assertIsNone(fine_stock.flank_stamp(tile,a,q,[]))
        fixed,parts,mask=fine_stock.flank_stamp(tile,a,q,[(74,31,87,94)])
        self.assertEqual(fixed.getpixel((81,60)),tile.getpixel((81,60)))
        self.assertEqual(mask.getpixel((81,60)),0)
        self.assertEqual([p['ko'] for b,p in parts],['공','연'])

    def test_two_readers_required(self):
        pic=Image.new('RGB',(210,60),'white')
        q=(0,0,*pic.size)
        def check(pair):
            with patch.object(gaps,'read_pair',return_value=pair):
                return gaps.large_vote(pic,q,None,lambda:False)
        self.assertIsNone(check([('四月の海',.99)]))
        self.assertIsNone(check([('四月の海',.95),('八月の海',.96)]))
        self.assertEqual(check([('四月の海',.95),('四月の海',.96)]),'四月の海')

    def test_dark_credit_and_rule(self):
        a=dict(auto_margin=True,role="caption",source="東京の小さな映画館")
        pic=Image.new("RGB",(18,182),"#111117")
        d=ImageDraw.Draw(pic)
        for y in range(5,170,16):
            d.ellipse((3,y,13,y+10),outline="white",width=2)
        clean=fine_stock.pale_column(pic,a,(242,242,240))
        self.assertLess(max(clean.getextrema()[0]),35)
        pic.paste((250,220,95),mask=pic.convert('L').point(lambda x:255 if x>120 else 0))
        gold=pic.transpose(Image.Transpose.TRANSPOSE)
        self.assertLess(max(fine_stock.pale_column(gold,a,(250,220,95)).getextrema()[0]),35)
        d.line((1,20,1,140),fill="white")
        self.assertIsNone(fine_stock.pale_column(pic,a,(250,220,95)))

    def test_raster_budget(self):
        regions=[]
        for i in range(8):
            a=ts.local_region(i,(22+i*25,40,31+i*25,190),'旅の思い出','여행의 추억','')
            a.update(auto_margin=True,vertical=True,role='caption')
            regions.append(a)
        self.assertEqual(ts.print_scale(Image.new('RGB',(770,1100)),regions),3)
        self.assertEqual(ts.print_scale(Image.new('RGB',(1550,1100)),regions),2)
        self.assertEqual(ts.print_scale(Image.new('RGB',(2150,1700)),regions),1)
        for a in regions:a.update(ink='#131313')
        output,issues=ts.compose(Image.new('RGB',(300,210),'white'),regions,[],scale=3)
        self.assertFalse(issues)
        self.assertEqual(output.size,(900,630))

    def test_angled_ribbon(self):
        band=Image.new('RGB',(344,85),'white')
        pen=ImageDraw.Draw(band)
        pen.rounded_rectangle((15,31,327,53),radius=10,fill='#99dcf0',outline='#162a34')
        for i in range(38,303,16):pen.rectangle((i,36,i+7,48),fill='#243342')
        band=band.rotate(-7,resample=Image.Resampling.BICUBIC,fillcolor='white')
        a=ts.local_region(0,(18,13,326,71),'新しい旅の思い出','새로운 여행의 추억','')
        a.update(angle=7,auto_margin=True,role='caption',ink='#243342')
        bounds,panel=fine_stock.ribbon_label(band,a,[],2,ts.fit_layer)
        self.assertEqual(panel.width,2*(bounds[2]-bounds[0]))
        self.assertIsNone(fine_stock.ribbon_label(band,a,[(125,32,141,56)],2,ts.fit_layer))

    def test_right_column_continuation(self):
        box1=(302,35,365,335)
        box2=(48,36,107,216)
        pic=Image.new('RGB',(410,392),'white')
        pair=[(box1,'青い空から始める','일본어'),(box2,'始める','일본어')]
        self.assertEqual(illustrated_rows.split_read(pic,pair),pair)
        with patch.object(illustrated_rows,'matching_edges',return_value=True):
            self.assertEqual(illustrated_rows.split_read(pic,pair)[0][1],'青い空から')
            repeated=[((302,20,365,391),pair[0][1],'일본어'),pair[1]]
            self.assertEqual(illustrated_rows.split_read(pic,repeated),repeated)

    def test_mouth_and_isolated_stroke(self):
        import enclosed
        art=Image.new('RGB',(130,114),'white')
        pen=ImageDraw.Draw(art)
        q=(50,64,76,88)
        pen.line([(56,83),(62,68),(69,83)],fill='black',width=2)
        self.assertFalse(enclosed.face_mark(art,q))
        for x in [30,74]:pen.ellipse((x,46,x+20,62),outline='black',width=2)
        self.assertTrue(enclosed.face_mark(art,q))

    def test_note_excludes_pointer(self):
        art=Image.new('RGB',(260,174),'white')
        pen=ImageDraw.Draw(art)
        pen.line((19,117,95,85),fill='black',width=6)
        for x in (102,131,160,187):
            pen.rectangle((x,57,x+19,91),outline='black',width=4)
        box,_,_,_=illustrated_rows.tighten_note(art,(76,40,219,107),False)
        self.assertEqual(box,(102,57,207,92))

    def test_dark_light_boundary(self):
        pic=Image.new('RGB',(620,60),'#202020')
        d=ImageDraw.Draw(pic)
        d.rectangle((0,23,620,60),fill='#e8e4da')
        for x in range(12,600,16):
            d.rectangle((x,8,x+5,16),fill='#cdcdcd')
            d.rectangle((x,31,x+6,47),fill='#191919')
        q=gaps.pm.PrintBox((8,2,608,55))
        first,second=gaps.contrasting_rows(pic,q)
        self.assertLess(first[3],second[1])
        words='今年の大会の日程について'
        def fake(pic,box,pad):
            return [(words if box==second else '受付場所はこちら',.98)]
        with patch.object(gaps,'read_pair',side_effect=fake):
            self.assertEqual(gaps.split_stock(pic,[(q,words,'일본어')],lambda:False)[0][0],second)
        with patch.object(gaps,'read_pair',return_value=[(words,.98)]):
            self.assertEqual(gaps.split_stock(pic,[(q,words,'일본어')],lambda:False)[0][0],q)

    def test_light_column(self):
        pic=Image.new('RGB',(105,228),'#701620')
        d=ImageDraw.Draw(pic)
        for y in range(46,178,29):
            d.rectangle((28,y,48,y+18),outline='white',width=3)
        q=gaps.pm.PrintBox((22,43,55,155))
        rows=[(q,'朝の空と','일본어')]
        ext=gaps.light_extent(pic,q)
        self.assertGreater(ext[3],174)
        with patch.object(gaps,'read_pair',return_value=[('朝の空と雲',.96)]):
            result=gaps.extend_print(pic,rows,lambda:False)
            self.assertEqual(result[0][:2],(ext,'朝の空と雲'))
            blocked=rows+[((22,158,56,183),'夕方','일본어')]
            self.assertEqual(gaps.extend_print(pic,blocked,lambda:False),blocked)
        with patch.object(gaps,'read_pair',return_value=[('別の文字',.96)]):
            self.assertEqual(gaps.extend_print(pic,rows,lambda:False),rows)

    def test_outside_margin(self):
        pic=Image.new('RGB',(106,230),'#903751')
        pen=ImageDraw.Draw(pic)
        for y in range(46,178,29):
            pen.rectangle((28,y,48,y+16),outline='white',width=3)
        q=(22,32,59,182)
        self.assertIsNone(fine_stock.edge_paper(pic,q,dict(vertical=True),(255,255,255)))
        pen.polygon([(54,28),(91,18),(62,172)],fill='white')
        m=fine_stock.edge_paper(pic,q,dict(vertical=True),(255,255,255))
        self.assertEqual(m.getpixel((35,0)),255)
        self.assertEqual(m.getpixel((6,14)),0)

    def test_ink_islands(self):
        pic=Image.new('RGB',(465,105),'white')
        d=ImageDraw.Draw(pic)
        for i in range(24,424,23):
            d.rectangle((i,26,i+10,70),fill='#ca1517')
        out=Image.new('RGB',pic.size,'white')
        d=ImageDraw.Draw(out)
        d.point((27,37),fill='#ca1517')
        d.point((39,41),fill='#ca1517')
        d.rectangle((80,42,102,58),fill='#ca1517')
        q=(14,18,443,78)
        fine_stock.specks(pic,out,q,[q])
        self.assertNotEqual(out.getpixel((27,37)),(255,255,255))
        fine_stock.specks(pic,out,q,[])
        self.assertEqual(out.getpixel((27,37)),(255,255,255))
        self.assertEqual(out.getpixel((39,41)),(202,21,23))
        self.assertEqual(out.getpixel((82,46)),(202,21,23))

if __name__=='__main__':unittest.main()
