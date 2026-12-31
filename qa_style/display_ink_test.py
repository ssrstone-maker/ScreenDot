"""Ground truth for overlapping display type, clipping and printed credits."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
import numpy as np
import api_typeset as ts
import display_ink as di


def row(box,**kwargs):
    return dict(dict(role='logo',box=box,auto_margin=True,source_bounds=box,angle=0,
                     source='発売',ko='발매',ink='#ffffff',outline='#000000',
                     fx={'shadow':['#000000',8,90]}),**kwargs)


class Display(unittest.TestCase):
    def test_no_duplicate_on_split_print(self):
        rows=[row((i*42,0,i*42+41,18),source=s)
              for i,s in enumerate(('限定キャラ','を含む','10連ガチャ'))]
        box=(0,0,126,20)
        self.assertTrue(ts.covered(box,rows,'限定キャうを含む10連ガチャ'))
        for s in ('限定キャうを含む11連ガチャ','限定キャラを含む10連ガチャ追加'):
            self.assertFalse(ts.covered(box,rows,s))
        self.assertFalse(ts.covered((0,20,126,40),rows,'限定キャラを含む10連ガチャ'))
        extra=dict(box=box,source='限定キャうを含む10連ガチャ',reidentified=True,local='PC 번역 검토')
        self.assertEqual(ts.reconcile_relocated(rows+[extra]),rows)
        for change in [dict(source='限定キャうを含む11連ガチャ'),dict(box=(0,20,126,40)),
                       dict(auto_margin=True),dict(local='사용자 사전 적용')]:
            self.assertEqual(len(ts.reconcile_relocated(rows+[dict(extra,**change)])),4)

    def test_auto_marks_reset_and_respect_explicit_guards(self):
        pic=Image.new('RGB',(200,100))
        a=row((10,10,70,70),source='4th',ko='4th')
        rows=[a,row((60,10,120,70))]
        di.prepare(pic,rows,[])
        self.assertTrue(a.get('_reletter'))
        self.assertFalse(ts.preserve(a))
        di.prepare(pic,rows,[(10,10,20,20)])
        self.assertNotIn('_reletter',a)
        a['auto_margin']=False
        di.prepare(pic,rows,[])
        self.assertNotIn('_reletter',a)

    def test_same_name_only_on_same_line(self):
        a=row((24,20,210,38),role='caption',source='ディレクター■山田太郎')
        extra=dict(box=(22,18,210,40),source='ティレクター-山田太郎',local='PC 번역 검토')
        self.assertEqual(ts.reconcile_relocated([a,extra]),[a])
        for change in [dict(source='ティレクター-山田花子'),dict(box=(22,42,210,64)),
                       dict(source='ティレクター-山田太郎2'),dict(local='사용자 사전 적용')]:
            self.assertEqual(len(ts.reconcile_relocated([a,dict(extra,**change)])),2)

    def test_decorated_caption_requires_distinct_colour(self):
        pic=Image.new('RGB',(176,40),'#484848')
        a=row((10,8,166,34),role='caption',source_bounds=(10,8,102,34),reidentified=True)
        di.prepare(pic,[a],[])
        self.assertEqual(a['box'][2],166)
        ImageDraw.Draw(pic).rectangle((111,12,154,26),'yellow')
        di.prepare(pic,[a],[])
        self.assertEqual(a['box'][2],102)

    def test_hollow_print(self):
        pic=Image.new('RGB',(226,104),'white')
        pen=ImageDraw.Draw(pic)
        for x in range(18,200,36):
            pen.rectangle((x,24,x+26,78),outline='black',width=3)
        a=row((14,20,215,86),surface='plain',fx={})
        tile,mask=di.flat_title(np.asarray(pic),(0,0,226,104),a,np.zeros((104,226),bool))
        self.assertTrue(mask[30,18])
        self.assertEqual(tile[30,18,0],255)

    def test_letter_avoids_ornament(self):
        a=row((0,0,110,38))
        layer=Image.new('RGBA',(36,20),'white')
        result=di.steer(a['box'],layer,{},[((52,0,58,38),None)],a)
        self.assertEqual(result.size,(110,38))
        self.assertIsNone(result.crop((52,0,58,38)).getbbox())
        self.assertEqual(np.asarray(result)[:,:,3].sum(),36*20*255)

    def test_printed_shadow_and_art(self):
        pic=Image.new('RGB',(150,100),'#5599dd')
        pen=ImageDraw.Draw(pic)
        pen.rectangle((20,25,75,73),'black')
        pen.rectangle((20,25,75,65),'white')
        pen.rectangle((86,1,110,99),'white')
        mask=di.outline_title(np.asarray(pic),(0,0,150,100),row((16,18,109,78)),np.zeros((100,150),bool))
        self.assertTrue(mask[72,39])
        self.assertFalse(mask[:,90:].any())

    def test_fine_print_preserves_rule_and_exclusion(self):
        im=Image.new('RGB',(110,130),'black')
        rows=[row((9,y,95,y+14),role='caption',outline='') for y in range(10,120,23)]
        pen=ImageDraw.Draw(im)
        pen.line((4,18,105,18),'white')
        pen.rectangle((36,12,38,13),'white')
        pen.rectangle((61,12,63,13),'white')
        page=im.copy()
        di.credits(im,page,rows,[(60,12,65,14)])
        self.assertEqual(page.getpixel((37,13)),(0,0,0))
        for point in ((37,18),(62,13)):self.assertEqual(page.getpixel(point),(255,255,255))

    def test_plain_poster_preserves_faint_vertical_grain(self):
        im=Image.new('RGB',(212,97),(46,33,29))
        pen=ImageDraw.Draw(im)
        pen.rectangle((79,0,83,96),(59,40,30))
        pen.rectangle((28,21,55,66),'white')
        pen.rectangle((132,21,162,66),'white')
        a=row((18,14,197,76),role='title',outline='',fx={})
        fill,mask=di.flat_title(np.asarray(im),(0,0,212,97),a,np.zeros((97,212),bool))
        self.assertFalse(mask[:,81].any())
        self.assertTrue(mask[46,39])
        self.assertLess(fill[46,39].max(),80)

    def test_decoration_below_caption(self):
        pic=Image.new('RGB',(180,95),'white')
        pen=ImageDraw.Draw(pic)
        pen.polygon([(41,35),(86,80),(139,35)],'#ea0000')
        pen.rectangle((32,31,148,57),'#311002')
        pen.rectangle((37,35,142,51),'#ffff55')
        a=row((32,30,150,65),role='caption',outline='#311002',ink='#ffff55',rim=8,fx={})
        page=Image.new('RGB',pic.size,'white')
        di.preserve_badges(pic,page,[a],[(80,60,82,77)])
        self.assertEqual(page.getpixel((85,66)),(234,0,0))
        self.assertEqual(page.getpixel((80,66)),(255,255,255))
        self.assertEqual(page.getpixel((85,42)),(255,255,255))


if __name__=='__main__':
    unittest.main()
