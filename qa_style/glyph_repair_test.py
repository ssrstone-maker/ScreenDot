"""Procedural, rights-free ground truth for the paid repair stage."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import api_typeset as ts
import glyph_repair as gr


class Repair(unittest.TestCase):
    def row(self,box=(12,15,310,78),**kw):
        a=dict(box=box,role='title',auto_margin=True,source_bounds=box,
               source='発売のお知らせ',ink='#c12423',angle=0)
        return dict(a,**kw)

    def test_indexed_title(self):
        rows=[self.row(box=(70,20,400,60))]
        self.assertTrue(ts.covered((3,9,404,74),rows,'２／発売のお知らせ'))
        self.assertFalse(ts.covered((3,9,404,74),rows,'２／発売のお知らせです'))
        self.assertFalse(ts.covered((3,59,404,110),rows,'２／発売のお知らせ'))
        self.assertFalse(ts.covered((3,9,404,74),rows,'2月発売のお知らせ'))

    def test_ocr_punctuation(self):
        a=self.row(source='今日はいい天気！')
        self.assertTrue(ts.covered(a['box'],[a],'今日はいい天気ノ'))
        self.assertTrue(ts.covered((7,0,315,94),[a],'今日はいい天気ノ'))
        self.assertFalse(ts.covered((7,0,404,94),[a],'今日はいい天気ノ'))
        self.assertFalse(ts.covered(a['box'],[a],'今日はいい天気よ'))
        self.assertFalse(ts.covered((12,67,310,128),[a],'今日はいい天気ノ'))
        a['source']='今日はいい天気'
        self.assertFalse(ts.covered(a['box'],[a],'今日はいい天気ノ'))

    def test_supported_ends(self):
        im=Image.new('RGB',(380,120),'white')
        draw=ImageDraw.Draw(im)
        draw.text((14,15),'発売のお知らせ',font=ImageFont.truetype('malgun.ttf',40),fill='#c12423')
        for automatic in (False,True):
            hits={0:(15,18,151,75)}
            gr.compare_bounds(im,[self.row(auto_margin=automatic)],hits)
            self.assertEqual(0 in hits,not automatic)
        hits={0:(15,18,151,75)}
        gr.compare_bounds(Image.new('RGB',im.size,'white'),[self.row()],hits)
        self.assertIn(0,hits)

    @patch('glyph_repair.probability',return_value=None)
    @patch('surface.MODEL',Path('nonexistent'))
    def test_known_background_and_protected_pixels(self,_):
        for gradient in (False,True):
            raw=np.full((106,370,3),245,np.uint8)
            if gradient:raw[:,:,1]=np.linspace(183,245,370,dtype=np.uint8)
            baseline=Image.fromarray(raw)
            p=ImageDraw.Draw(baseline)
            p.line((0,88,369,88),fill='black',width=3)
            p.rectangle((282,35,330,64),fill='#c12423')
            im=baseline.copy()
            ImageDraw.Draw(im).text((15,14),'日本の文字',font=ImageFont.truetype('malgun.ttf',39),fill='#c12423')
            out=im.copy()
            gr.refine(im,out,[self.row()],[(278,30,332,68)],{},lambda a:False)
            base=np.asarray(baseline).astype(int)
            written=np.max(abs(np.asarray(im)-base),2)>40
            error=np.max(abs(np.asarray(out)-base),2)
            self.assertGreater(written.sum(),1000)
            self.assertLess(error[written].mean(),7)
            self.assertEqual(error[:,278:].max(),0)
            self.assertEqual(error[85:].max(),0)

    def test_connected_art(self):
        src=np.full((90,190,3),255,np.uint8)
        src[40:,54:56]=0
        src[20:41,90:94]=0
        old=np.full_like(src,255)
        interior=np.zeros((90,190),bool)
        interior[10:65,10:155]=True
        gr.protect_contours(src,old,interior,None,np.zeros_like(interior))
        self.assertEqual(old[45,54,0],0)
        self.assertEqual(old[25,92,0],255)

    def test_large_title_sharing_colour_with_art(self):
        row=self.row((40,70,340,220),ink='#FFFFFF')
        pic=Image.new('RGB',(400,260),'#2165a8')
        draw=ImageDraw.Draw(pic)
        draw.polygon([(185,0),(399,0),(399,180)],fill='white')
        draw.text((52,102),'ABC',font=ImageFont.truetype('malgun.ttf',60),fill='white')
        plate=pic.copy()
        ImageDraw.Draw(plate).rectangle((40,70,339,219),fill='#2165a8')
        gr.preserve_edges(pic,plate,[row],[],lambda _:False)
        self.assertEqual(plate.getpixel((320,85)),(255,255,255))
        self.assertEqual(plate.crop((52,100,200,199)).getcolors(),[(148*99,(33,101,168))])

    def test_punctuation_and_art(self):
        row=self.row((35,10,170,86),source_bounds=(35,10,196,86),source='テスト。',ink='#111111')
        pic=Image.new('RGB',(230,100),'white')
        ImageDraw.Draw(pic).ellipse((175,63,187,75),outline='#111111',width=2)
        for blocked in [[],[(170,60,190,76)]]:
            page=pic.copy()
            gr.punctuation(pic,page,[row],blocked,lambda _:False)
            self.assertEqual(page.tobytes()==pic.tobytes(),bool(blocked))

    def test_post_guard_check(self):
        pic=Image.new('RGB',(330,100),'white')
        ImageDraw.Draw(pic).rectangle((55,30,109,60),fill='#c12423')
        for guard in ([],[((100,40,230,130),None)]):
            row=self.row()
            gr.verify(pic,pic.resize((660,200)),[row],guard,2,lambda _:False)
            self.assertEqual('원문 잔여 의심' in row.get('proof',[]),not guard)

    def test_manual_and_locked(self):
        for a in [self.row(auto_margin=False),self.row(unlocated=True)]:
            im=Image.new('RGB',(330,110),'white')
            with patch.object(gr,'probability',side_effect=AssertionError()):
                gr.refine(im,im.copy(),[a],[],{},lambda a:False)

if __name__=='__main__':
    unittest.main()
