"""Synthetic controls for background cleanup and protected lettering."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from PIL import Image,ImageDraw
import numpy as np
import ink_layers as ink


def color(s):
    return tuple(bytes.fromhex(s[1:])) if s else None


class InkLayers(unittest.TestCase):
    def test_shared_keyline_and_guard(self):
        for w in (130,230):
            pic=Image.new('RGB',(w+64,115),'#cfafbb')
            draw=ImageDraw.Draw(pic)
            draw.rectangle((30,20,w+30,85),'#2047af','white',6)
            boxes=[(30,20,w//2+23,86),(w//2+38,20,w+31,86)]
            rows=[dict(box=q,role='logo',fx={'rim':True},ink='#2047af',outline='#ffffff') for q in boxes]
            out=pic.copy()
            ink.repair(pic,out,rows,[(q,i,a) for i,(q,a) in enumerate(zip(boxes,rows))],[(52,39,62,49)],color)
            self.assertEqual(out.getpixel((56,41)),pic.getpixel((56,41)))
            self.assertEqual(out.getpixel((w//2+30,52)),(207,175,187))
            self.assertEqual(out.getpixel((3,2)),pic.getpixel((3,2)))

    def test_print_color_and_nearby_art(self):
        for shade in ['#cf1856','#266ad8','#00ab36']:
            pic=Image.new('RGB',(260,130),'white')
            draw=ImageDraw.Draw(pic)
            rows=[]
            for x in (28,112):
                q=(x,20,x+88,110)
                draw.rectangle((x+6,27,x+72,103),outline=shade,width=13)
                rows.append(dict(box=q,role='title',ink=shade,outline='#ffffff',surface='art'))
            draw.line((215,0,215,128),shade,6)
            out=pic.copy()
            ink.repair(pic,out,rows,[(a['box'],i,a) for i,a in enumerate(rows)],[],color)
            self.assertTrue(np.asarray(out)[32,35].min()>240)
            self.assertEqual(out.getpixel((215,62)),pic.getpixel((215,62)))

    def test_thin_rule(self):
        im=Image.new('RGB',(265,130),'#e1c489')
        draw=ImageDraw.Draw(im)
        draw.line((0,60,264,60),'black',1)
        for i in range(40,225,37):
            draw.rectangle((i,38,i+10,80),'black')
        a=dict(box=(31,28,244,90),role='caption',source='単語',face='pen',surface='art',em=39,ink='#000000')
        out=im.copy()
        ink.repair(im,out,[a],[(a['box'],0,a)],[(0,59,265,62)],color)
        self.assertTrue(np.array_equal(np.asarray(im)[60],np.asarray(out)[60]))
        self.assertGreater(out.getpixel((45,42))[0],170)

    def test_keep_divider(self):
        a=dict(box=(10,5,51,96),role='logo',vertical=True,ko='마음',guards=[(9,47,53,51)])
        items=[(a['box'],0,a)]
        ink.arrange(None,None,[a],items,[],a['guards'])
        self.assertEqual([s['ko'] for _,_,s in items],['마','음'])
        self.assertTrue(all(not ink.adjacent(q,a['guards'][0],0) for q,_,s in items))

    def test_preserve_unrelated_line(self):
        pic=Image.new('RGB',(300,100),'white')
        out=pic.copy()
        q=(10,10,290,68)
        a=dict(box=q,role='text',ko='내용',ink='#202020')
        ink.repair(pic,out,[a],[(q,0,a)],[],color)
        self.assertEqual(pic.tobytes(),out.tobytes())
        self.assertNotIn('repair',a)


if __name__=='__main__':unittest.main()
