"""Offline omission guards. No model downloads, paid requests or image fixtures."""
from pathlib import Path
import sys, unittest
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
import numpy as np
import print_gaps as gaps, missing_lines as ml, delivery_checks as checks
import api_composite as editor,vision

class Guards(unittest.TestCase):
    def setUp(self):
        self.pic=Image.new('RGB',(530,60),'#212121')
        pen=ImageDraw.Draw(self.pic)
        for x in range(10,500,7):pen.rectangle((x,13,x+2,21),fill='white')
        self.boxes=[gaps.pm.PrintBox(q) for q in [(10,10,52,24),(340,10,500,24)]]
        self.rows=[(q,s,'일본어') for q,s in zip(self.boxes,['発売','限定価格'])]
        self.value='発売記念プレゼント特別企画お申し込み期間33日間限定価格'

    def test_broken_line(self):
        self.assertTrue(gaps.continuous_ink(self.pic,*self.boxes))
        with patch.object(gaps,'read_pair',return_value=[(self.value,.99)]), \
             patch.object(gaps.pm,'crop_read',return_value=self.value) as read:
            def run(stop=False):
                return gaps.recover_middle(self.pic,self.rows,lambda:stop,SimpleNamespace(precise=True))
            self.assertEqual(run(True),self.rows)
            self.assertEqual([s for q,s,l in run()],[self.value])
            read.side_effect=[self.value]+[self.value.replace('33','38')]*2
            self.assertEqual(run(),self.rows)
            self.pic.paste('black',(84,0,173,60))
            self.assertFalse(gaps.continuous_ink(self.pic,*self.boxes))
            self.assertEqual(run(),self.rows)

    def test_numbers(self):
        for src,tr,target in [
            ('33回転、800円','33 800','33회전 800엔'),
            ('３３回転','33 회전','33 회전'),('800円','800 엔','800 엔'),
            ('800円','900','900'),('800円','₩800','₩800'),('8円形','8','8'),
            ('10ページ','총 10 쪽','총 10 쪽'),('10日間','10','10일간')]:
            self.assertEqual(checks.quantity_units(src,tr,{}),target)

    def test_votes(self):
        im=np.full((27,120,3),255,np.uint8)
        def run():return ml.agree(im,4,'second',lambda:False)
        with patch.object(vision,'read',return_value=('大感謝祭',.97)):
            self.assertEqual(run(),'大感謝祭')
        with patch.object(vision,'read',side_effect=[('大感謝祭',.98),('大収穫祭',.98)]*2):
            self.assertIsNone(run())

    def test_touching_repeat(self):
        other=[dict(box=(0,0,100,26),source='期間限定')]
        self.assertFalse(editor.typeset.covered((0,25,100,50),other,'期間限定'))
        self.assertTrue(editor.typeset.covered((0,1,100,26),other,'期間限定'))

    def test_local_retry(self):
        import completion,pc_specs,local_engine
        def translate(rows,checked,progress,terms):
            checked[0]='도쿄 10명'
        rows=[(dict(box=(2,1,30,12),source=s,ko=k),'일본어') for s,k in
              [('東京10名',''),('東京11名',''),('東京10名','이미 처리됨'),('東京10名','')]]
        retry=editor.typeset.rescue_local_text
        with patch.object(local_engine,'available',return_value=True), \
             patch.object(local_engine,'loaded',return_value=True), \
             patch.object(pc_specs,'advice',return_value=['사양 부족']) as limits, \
             patch.object(completion,'finish_residual',side_effect=translate) as generate:
            self.assertEqual(retry(rows,lambda:False),0)
            limits.return_value=[]
            self.assertEqual(retry(rows,lambda:True),0)
            generate.assert_not_called()
            self.assertEqual(retry(rows,lambda:False),2)
            self.assertEqual(generate.call_count,2)
            self.assertEqual([a['ko'] for a,m in rows],['도쿄 10명','','이미 처리됨','도쿄 10명'])

    def test_isolated_ink(self):
        import poster_ink
        q=gaps.pm.PrintBox((40,40,160,160))
        q.bright_glyph=True
        pic=Image.new('RGB',(230,230),'#333333')
        pen=ImageDraw.Draw(pic)
        for x in range(50,155,23):pen.rectangle((x,49,x+10,151),fill='white')
        image=poster_ink.render(pic,[(q,'時','일본어')],['시'],'',lambda _:None,{'candidates':[]},[])
        self.assertEqual(image.size,pic.size)
        self.assertNotEqual(pic.crop(q).tobytes(),image.crop(q).tobytes())
        self.assertEqual(pic.crop((0,0,230,39)).tobytes(),image.crop((0,0,230,39)).tobytes())

    def test_no_retry_or_bypass(self):
        def recover(pic,regions,*args):
            regions.append(dict(ko='검사',source='検査',box=(1,1,20,18),ink='#000000'))
            return '복구'
        receipt=dict(cost=.012,status='출력 한도 도달')
        w=editor.Edit()
        w.key='test'
        w.pic=self.pic
        w.request=({},(530,60),'original')
        w.expected=w.prices=None
        w.language='일본어'
        w.plan={'protect':[]}
        with patch.object(editor.typeset,'payload',return_value={}), \
             patch.object(editor.meter,'post',side_effect=editor.meter.ImageOutputLimit(receipt)) as send, \
             patch.object(editor.typeset,'audit',side_effect=recover) as audit, \
             patch.object(editor.typeset,'print_scale',return_value=1), \
             patch.object(editor.typeset,'compose',return_value=(self.pic,{})):
            w.whole=True
            w.run()
            self.assertEqual((send.call_count,w.key,w.receipt,w.result),(1,'',receipt,self.pic))
            self.assertIn('PC 단독',w.audit)
            w.whole=False
            w.run()
            self.assertIsNone(w.result)
            self.assertEqual(audit.call_count,1)
            send.side_effect=ValueError('요청 거절')
            w.whole=True
            w.run()
            self.assertEqual((w.error,audit.call_count),('요청 거절',1))

    def test_credits_preserve_disputed_and_owned_columns(self):
        import credit_grid
        boxes=[(15*i,10,15*i+10,50) for i in range(1,9)]
        names=['春夏秋冬','大日本','夏休み','東京大学','空と水','上映中','花火大会','晴天']
        def read(pic,rects,progress):
            values=names.copy()
            if rects!=boxes:values[1]='大自然'
            return list(zip(rects,values))
        with patch.object(ml,'column_groups',return_value=[(False,boxes)]),patch.object(credit_grid,'montage',side_effect=read):
            progress=lambda _:None
            progress.precise=True
            out=list(ml.read_columns(self.pic,[boxes[0]],[],progress,lambda:False))
            self.assertEqual([s for q,s in out],names[2:])
            self.assertEqual(list(ml.read_columns(self.pic,[],[],progress,lambda:True)),[])

if __name__=='__main__':unittest.main()
