"""Synthetic offline regressions for tightly adjacent artwork and ink."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import stock_details as stock


class DetailTests(unittest.TestCase):
    def button(self):
        ramp=np.repeat(np.linspace(110,20,40,dtype='uint8')[:,None],138,axis=1)
        im=Image.fromarray(ramp).convert('RGB')
        draw=ImageDraw.Draw(im)
        for x in (12,49):
            draw.rectangle((x,8,x+23,32),fill='white')
        draw.ellipse((97,6,121,30),outline='white',width=4)
        draw.line((118,28,126,36),fill='white',width=4)
        return im,dict(box=(0,0,138,40),ink='#FFFFFF',surface='gradient',
                       ko='기능',role='text',auto_margin=True)

    def test_icon_and_gradient(self):
        im,a=self.button()
        page=Image.new('RGB',im.size)
        box=stock.label_icon(im,page,a)
        self.assertLess(box[2],95)
        self.assertGreater(box[2],70)
        self.assertEqual(page.crop((93,0,138,40)).tobytes(),im.crop((93,0,138,40)).tobytes())
        self.assertEqual(np.ptp(np.asarray(page)[:,:80],axis=1).max(),0)

    def test_manual_or_protected_button(self):
        im,a=self.button()
        for auto,guard in [(False,[]),(True,[(100,12,123,26)])]:
            a['auto_margin']=auto
            items=[(a['box'],0,a)]
            page=im.copy()
            stock.separate(im,page,items,[a],guard)
            self.assertEqual(im.tobytes(),page.tobytes())
            self.assertEqual(items[0][0],a['box'])

    def test_seal_frame(self):
        im=Image.new('RGB',(64,90),'white')
        draw=ImageDraw.Draw(im)
        draw.rectangle((19,17,42,67),outline='#9C2020',width=2)
        draw.rectangle((26,23,34,53),fill='#A22E2F')
        a=dict(box=(20,18,42,66),ink='#A22E2F',surface='plain',
               role='text',ko='성명',_pen=True,vertical=True)
        page=im.copy()
        self.assertIsNotNone(stock.stamp(im,page,a,[]))
        self.assertEqual(page.getpixel((28,29)),(255,255,255))
        self.assertEqual(page.getpixel((19,34)),im.getpixel((19,34)))
        self.assertIsNone(stock.stamp(im,page,a,[(20,20,44,60)]))

    def test_rule_across_notes(self):
        pic=Image.new('RGB',(200,226),'#94987C')
        ImageDraw.Draw(pic).line((76,1,76,223),fill='#272725',width=2)
        page=pic.copy()
        ImageDraw.Draw(page).rectangle((57,48,87,178),fill='#94987C')
        rows=[dict(box=(30,y,118,y+30),angle=11,role='text',em=19,_pen=True,
                   surface='art',auto_margin=True) for y in (40,76,110,144)]
        self.assertIsNotNone(stock.dividing_stroke(pic,page,rows,[(74,61,78,68)]))
        self.assertEqual(pic.getpixel((76,88)),page.getpixel((76,88)))
        self.assertNotEqual(pic.getpixel((76,63)),page.getpixel((76,63)))
        self.assertIsNone(stock.dividing_stroke(pic,page,rows[:1],[]))

    def test_caption_spill_requires_matching_paper(self):
        base=(248,231,209)
        im=Image.new('RGB',(180,88),base)
        rows=[dict(box=(x,0,x+7,42),vertical=True,auto_margin=True,_pen=True)
              for x in range(5,91,19)]
        rows.append(dict(box=(18,56,162,74),role='caption',auto_margin=True,surface='plain'))
        ImageDraw.Draw(im).rectangle((40,57,130,73),fill='black')
        for match in (False,True):
            page=im.copy()
            draw=ImageDraw.Draw(page)
            draw.rectangle((40,57,130,73),fill=(252,246,237))
            if not match:draw.rectangle((162,55,179,74),fill='white')
            stock.paper_grain(im,page,rows,[(92,55,102,73)])
            self.assertEqual(page.getpixel((95,62)),(252,246,237))
            self.assertEqual(page.getpixel((61,64))[2]<215,match)

    def test_adjacent_trim_and_protected_strip(self):
        im=Image.new('RGB',(240,100),'#482489')
        draw=ImageDraw.Draw(im)
        draw.rectangle((190,18,194,76),fill='white')
        draw.rectangle((195,18,220,76),fill='#ED4390')
        a=dict(box=(15,20,194,80),role='title',auto_margin=True,
               ink='#70ACFD',outline='#FFFFFF',
               fx=dict(gradient=['#397AF1',100,90],rim=['#482489',6,0]))
        page=im.copy()
        ImageDraw.Draw(page).rectangle((180,38,195,51),fill='#482489')
        stock.adjacent_keyline(im,page,a,[(192,39,196,41)])
        self.assertEqual(page.getpixel((194,44)),(255,255,255))
        self.assertEqual(page.getpixel((195,44)),im.getpixel((195,44)))
        self.assertEqual(page.getpixel((194,40)),(72,36,137))

    def test_disconnected_outline_preserves_counter(self):
        from decorated_stock import close_keyline
        layer=Image.new('RGBA',(96,44))
        draw=ImageDraw.Draw(layer)
        draw.rectangle((2,2,41,41),fill='white')
        draw.rectangle((5,5,38,38),fill='#308CEE')
        draw.ellipse((51,4,85,38),outline='#308CEE',width=9)
        out=close_keyline(layer,(255,255,255),3)
        self.assertEqual(out.getpixel((50,21)),(255,255,255,255))
        self.assertEqual(out.getpixel((68,21))[3],0)

    def test_burst_requires_matching_period_and_radius(self):
        from backing_repair import radial_gap
        j=np.arange(-12,13)
        r=np.where(j%2==0,250,270)
        pts=np.column_stack((300-r*np.cos(.05*j),170+r*np.sin(.05*j)))
        ends=pts[abs(j)>=5]
        fit=radial_gap(ends,107,233,120)
        np.testing.assert_allclose(fit,pts[abs(j)<=5],atol=.01)
        ends[-5:,1]+=18
        self.assertIsNone(radial_gap(ends,107,233,120))
        self.assertIsNone(radial_gap(ends[:4],107,233,120))

    def test_tinted_residual(self):
        im=Image.new('RGB',(130,87),'white')
        ImageDraw.Draw(im).rectangle((23,34,69,51),fill='red')
        page=Image.new('RGB',im.size,'white')
        ImageDraw.Draw(page).rectangle((21,32,71,53),fill='#FFEEEE')
        style=dict(auto_margin=True,surface='plain',angle=-6,ink='#FF0000',role='title',
                   box=(18,25,108,70),em=26,emphasis=[['!', '#000000']])
        stock.pale_fringe(im,page,style,[(37,20,41,62)])
        self.assertEqual(page.getpixel((25,38)),(255,255,255))
        self.assertEqual(page.getpixel((38,38)),(255,238,238))


if __name__=='__main__':unittest.main()
