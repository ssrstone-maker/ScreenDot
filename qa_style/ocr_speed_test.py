"""Offline parity, isolation and scheduling checks. No keys or downloads."""
import os, sys, unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ['QT_QPA_PLATFORM']='offscreen'
import cv2 as cv
import numpy as np
from PIL import Image
import lens, vision, pc_specs, page_inventory as inv, api_composite as editor
app=lens.app()


class Speed(unittest.TestCase):
    def test_detector_values(self):
        im=np.tile(np.arange(256,dtype=np.uint8)[:,None,None],(1,1,3))
        old=np.float32((im/255.-[.485,.456,.406])/[.229,.224,.225])
        np.testing.assert_array_equal(cv.LUT(im,vision._detector_lut),old)

    def test_job_local_cache(self):
        im=np.zeros((24,32,3),np.uint8)
        probs=np.ones((1,1,64,64),np.float32)
        with patch.object(vision,'forward',return_value=probs) as forward:
            with vision.ocr_session():
                found=vision._detections(im)
                found.clear()
                self.assertTrue(vision._detections(im.copy()))
                self.assertEqual(forward.call_count,1)
                vision._detections(im,Path('other'))
                vision._detections(im.reshape(32,24,3))
                im[0,0,0]=1
                vision._detections(im)
                self.assertEqual(forward.call_count,4)
            with vision.ocr_session():
                vision._detections(im)
            self.assertEqual(forward.call_count,5)
        with patch.object(vision,'_read',return_value=('文字',.99)) as read, vision.ocr_session():
            vision.read(im,'japan')
            vision.read(im.copy(),'japan')
            vision.read(im,'ch')
            vision.read(im,'japan',spans=[])
            self.assertEqual(read.call_count,3)
        self.assertIsNone(vision._ocr_memo.get())

    def test_tile_order_and_cancel(self):
        im=np.arange(6,dtype=np.uint8).reshape(1,6,1)
        areas=[(x,0,x+1,1) for x in range(6)]
        with patch.object(inv,'tiles',return_value=areas), patch.object(Path,'is_file',return_value=True), \
             patch.object(vision,'_detections',side_effect=lambda a,m:int(a[0,0,0])), \
             patch.object(vision,'_lines',side_effect=lambda n,w,h:n), patch.object(pc_specs,'machine') as pc:
            for threads,ram in [(4,32),(16,8),(16,32)]:
                pc.return_value=pc_specs.Machine(threads,ram)
                self.assertEqual(list(inv._tile_batches(im,vision,lambda:False)),list(zip(areas,range(6))))
            def limited_pool(*args):
                yield 1
                raise RuntimeError('worker unavailable')
            with patch('concurrent.futures.ThreadPoolExecutor.map',side_effect=limited_pool):
                self.assertEqual(list(inv._tile_batches(im,vision,lambda:False)),list(zip(areas,range(6))))
            stop=Event()
            stream=inv._tile_batches(im,vision,stop.is_set)
            next(stream)
            stop.set()
            self.assertEqual(list(stream),[])

    def test_overlap_and_recovery(self):
        for failure in ('none','prepare','send'):
            started,posted=Event(),Event()
            def prepare(*args):
                started.set()
                if not posted.wait(5) or failure=='prepare':raise RuntimeError()
                return ['local']
            def post(*args,**kw):
                posted.set()
                if not started.wait(5):raise AssertionError('not overlapping')
                if failure=='send':raise ValueError('rejected')
                return [{}],dict(status='응답 완료')
            w=editor.Edit()
            w.pic=Image.new('RGB',(200,80))
            w.request=({},w.pic.size,'original')
            w.memo={'test':1}
            w.expected=w.prices=None
            w.language='일본어'
            w.whole=True
            w.key='test'
            w.plan={'inventory':[{}],'protect':[]}
            with patch.object(editor,'_prepare_source',side_effect=prepare), \
                 patch.object(editor.typeset,'payload',return_value={}), \
                 patch.object(editor.meter,'post',side_effect=post) as send, \
                 patch.object(editor.meter,'record_layout'), patch.object(inv,'review_remaining',return_value=[]), \
                 patch.object(editor.typeset,'audit',return_value='') as audit, \
                 patch('source_map.relocate',return_value=[]) as locate, \
                 patch.object(editor.typeset,'print_scale',return_value=1), \
                 patch.object(editor.typeset,'compose',return_value=(w.pic,{})):
                w.run()
                self.assertEqual((w.key,w.memo,send.call_count),('',{},1))
                if failure=='send':
                    self.assertEqual(w.error,'rejected')
                    audit.assert_not_called()
                else:
                    self.assertEqual(w.error,'')
                    audit.assert_called_once()
                    self.assertEqual(locate.call_args.kwargs['lines'],None if failure=='prepare' else ['local'])


if __name__=='__main__':unittest.main()
