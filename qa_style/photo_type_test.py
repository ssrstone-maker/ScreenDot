"""Photo title cleanup must keep the original silhouette and nearby type."""
from pathlib import Path
import sys, unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
import photo_type


def example(mirror=False):
    bg=(168,132,139)
    fg=(21,26,26)
    stock=Image.new('RGB',(560,410),bg)
    draw=ImageDraw.Draw(stock)
    draw.rectangle((164,15,395,390),fill=fg)
    printed=stock.copy()
    d=ImageDraw.Draw(printed)
    for x in (185,285):
        d.rectangle((x,145,x+86,260),fill='white')
        d.rectangle((x+18,165,x+69,225),fill=fg)
    for x in (36,80,117):
        d.rectangle((x,81,x+24,151),fill=fg)
    d.rectangle((152,127,163,148),fill=fg)
    d.rectangle((164,127,172,148),fill='white')
    boxes=[(180,140,375,265),(28,77,177,156)]
    if mirror:
        boxes=[(560-r,t,560-l,b) for l,t,r,b in boxes]
        return stock.transpose(Image.Transpose.FLIP_LEFT_RIGHT),printed.transpose(Image.Transpose.FLIP_LEFT_RIGHT),boxes
    return stock,printed,boxes


class SilhouetteTest(unittest.TestCase):
    def test_inverse_crossing(self):
        for mirror in (False,True):
            stock,printed,boxes=example(mirror)
            rect,patch,mask,slots=photo_type.plan(printed,boxes,{0,1})
            self.assertEqual(set(slots),{0,1})
            restored=printed.copy()
            restored.paste(patch,rect,mask)
            delta=np.abs(np.asarray(restored,dtype=np.int16)-np.asarray(stock)).max(2)
            self.assertFalse(delta[:70].any())
            self.assertFalse(delta[269:].any())
            self.assertFalse(delta[:,180:375].any())
            self.assertLess((delta>45).sum(),40)
            self.assertTrue(slots[1][0]>395 if mirror else slots[1][2]<164)

    def test_excluded_or_missing_evidence(self):
        stock,printed,boxes=example()
        self.assertIsNone(photo_type.plan(printed,boxes,{0}))
        self.assertIsNone(photo_type.plan(printed,boxes,{0,1},[(151,110,186,143)]))
        self.assertIsNone(photo_type.plan(stock,boxes,{0,1}))
        self.assertIsNone(photo_type.plan(printed,[boxes[0],(15,276,138,370)],{0,1}))

if __name__=='__main__':unittest.main()
