"""Offline checks for locating small type and cleaning text before typesetting."""
import sys, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import page_inventory as inv,api_typeset as ts,stroke_restore,print_crosscheck


class CoverageDetail(unittest.TestCase):
    def test_separators_are_not_extra_lines(self):
        q=(20,15,480,40)
        rows=[dict(box=q,source='特別イベント情報―明日から発売')]
        self.assertTrue(ts.covered(q,rows,'特別イベント情報一明日から発売'))
        self.assertTrue(ts.covered((16,9,484,47),rows,'特別イベント情報一明日から発売'))
        self.assertFalse(ts.covered(q,rows,'特別イベント情報一明日から発売中'))
        self.assertFalse(ts.covered(q,rows,'特別イベント情報―明日から発売一'))
        self.assertFalse(ts.covered((20,43,480,68),rows,'特別イベント情報一明日から発売'))

    def test_partial_badge_requires_matching_reading(self):
        from poster_map import PrintBox
        p=Image.new('RGB',(620,300),'gray')
        rows=[(PrintBox((21,31,115,55)),'ボーナス','일본어')]
        for s in ('ボーナス','ポイント'):
            with patch.object(print_crosscheck,'outlined_labels',return_value=[((16,22,138,62),s,'일본어')]):
                checked=print_crosscheck.crosscheck_page(p,rows,lambda:False)
            self.assertEqual(len(checked),1)
            self.assertEqual(checked[0][1],'ボーナス')
            self.assertIsInstance(checked[0][0],PrintBox)
            self.assertEqual(getattr(checked[0][0],'contrast_label',False),s=='ボーナス')

    def test_mixed_credit_and_opaque_token(self):
        import short_ja
        self.assertEqual(short_ja.short('ゆめレイド/ ZXAAQZ','',{}),'유메 레이드 / ZXAAQZ')
        self.assertEqual(short_ja.title_phrase('小さな王国探検記'),'작은 왕국 탐험기')
        self.assertEqual(short_ja.title_phrase('冒険者観察日記'),'모험가 관찰 일기')
        self.assertIsNone(short_ja.title_phrase('未知の宇宙探検記'))

    def test_restore_cut_stroke_only(self):
        import source_map
        for vertical in (False,True):
            pic=Image.new('RGB',(310,100),'white')
            draw=ImageDraw.Draw(pic)
            for x in range(20,280,55):
                draw.rectangle((x,23,x+29,65),fill='#CB1E45')
            def rect(l,t,r,b):
                return (t,l,b,r) if vertical else (l,t,r,b)
            if vertical:pic=pic.transpose(Image.Transpose.TRANSPOSE)
            a=dict(box=rect(18,18,280,70),auto_margin=True,vertical=vertical,
                   role='title',ink='#CB1E45')
            found={0:rect(33,16,280,72)}
            source_map.retain_strokes(pic,[a,dict(box=rect(10,71,260,95))],found)
            self.assertEqual(found[0],a['box'])
            # A separate mark beyond a cut, or an occupied strip, is protected.
            for start,b in [(55,rect(12,80,100,95)),(33,rect(18,30,32,69))]:
                original=rect(start,18,280,70)
                found={0:original}
                source_map.retain_strokes(pic,[a,dict(box=b)],found)
                self.assertEqual(found[0],original)

    def test_no_ocr_can_still_zoom(self):
        p=Image.new('RGB',(840,600),'white')
        self.assertFalse(inv.uncovered_runs(p,[]))
        ImageDraw.Draw(p).text((400,300),'期間限定発売中',
                                font=ImageFont.truetype('YuGothB.ttc',17),fill='black')
        extra=inv.uncovered_runs(p,[])
        self.assertTrue(extra)
        self.assertFalse(inv.uncovered_runs(p,[dict(box=(390,290,544,348))]))
        for level in ('high','low'):
            body,size,detail,fees=ts.request_plan(p,'일본어',None,'gpt-6.3-astra',level)
            old=fees['total']
            self.assertEqual(inv.attach(body,p.size,[],fees,extra),0)
            self.assertEqual(bool(body.get('_views')),level=='high')
            self.assertEqual(fees['total']>old,level=='high')
            payload=ts.payload(p,body,size,detail)
            self.assertNotIn('_views',payload)
            self.assertNotIn('_inventory',payload)
            self.assertEqual(payload['text']['format']['name'],'page_v2')
            self.assertEqual(sum(i['type']=='input_image' for i in payload['input'][0]['content']),
                             2 if level=='high' else 1)

    def test_short_names_and_repeated_labels(self):
        pic=Image.new('RGB',(310,100),'white')
        ImageDraw.Draw(pic).ellipse((170,17,230,35),fill='black')
        for text in ('駅','東京'):
            z=dict(id=1,box=(150,10,250,48),text=text,alt=text,agreed=True,votes=3)
            row=dict(source=text,box=(10,10,100,48),ko='역')
            self.assertEqual(len(inv.reconcile(pic,[z],[row],lambda:False)),1)
            for changes in ({'ko':''},{'unlocated':True}):
                self.assertEqual(inv.review_remaining([z],[dict(row,box=z['box'],**changes)]),[z])
            self.assertFalse(inv.review_remaining([z],[dict(row,box=z['box'])]))
            self.assertFalse(inv.reconcile(pic,[dict(z,votes=2)],[row],lambda:False))
        z.update(text='東京国際映画祭',alt='東京国際映画祭')
        row.update(source='東京国際映画',box=z['box'])
        self.assertFalse(inv.reconcile(pic,[z],[row],lambda:False))
        self.assertTrue(z.get('unresolved'))

    def test_auxiliary_failure_keeps_primary(self):
        with patch.object(print_crosscheck,'_outlined_labels',side_effect=RuntimeError()):
            self.assertEqual(list(print_crosscheck.outlined_labels(None,[],lambda:False)),[])

    def test_matching_labels_and_protection(self):
        a=dict(box=(20,18,240,68),role='logo',auto_margin=True,outline='#FFFFFF')
        self.assertTrue(stroke_restore.paired_rims(a,dict(a,box=(8,59,250,110))))
        for other in (dict(a,box=(20,21,239,64)),dict(a,box=(8,59,250,110),role='caption')):
            self.assertFalse(stroke_restore.paired_rims(a,other))
        pic=Image.new('RGB',(270,100),(83,48,69))
        draw=ImageDraw.Draw(pic)
        draw.rectangle((22,19,236,66),fill='white')
        draw.rectangle((27,23,233,62),fill=(203,28,113))
        page=pic.copy()
        ImageDraw.Draw(page).rectangle((20,18,211,68),fill=(83,48,69))
        before=page.copy()
        stroke_restore.finish_pigment(pic,page,a,(203,28,113),(255,255,255),[(229,15,246,70)])
        self.assertTrue(a.get('pigment_repair'))
        self.assertLess(np.max(np.asarray(page)[21:65,214:222]),180)
        self.assertEqual(before.crop((229,15,246,70)).tobytes(),page.crop((229,15,246,70)).tobytes())
        self.assertEqual(before.crop((0,0,270,10)).tobytes(),page.crop((0,0,270,10)).tobytes())


if __name__=='__main__':
    unittest.main()
