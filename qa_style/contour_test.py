"""Offline, synthetic tests for typography, stripe continuity and art protection."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw
import contour_type as ct,stroke_ownership as so,column_flow


class Geometry(unittest.TestCase):
    def test_color_ownership(self):
        text,colors=ct.transcript([dict(ko='하늘 바다 하늘',ink='#010203',
                            emphasis=[('하늘','#0044FF')],occurrences=[2]),
                            dict(ko='이니까',ink='#FF0011')])
        self.assertEqual(text,'하늘 바다 하늘이니까')
        self.assertEqual(colors,[(1,2,3)]*4+[(0,68,255)]*2+[(255,0,17)]*3)
        paper=np.zeros((150,110),np.uint8)
        cv.ellipse(paper,(55,75),(53,70),0,0,360,1,-1)
        layer,em,lines=ct.render(text,colors,paper>0,720,24)
        self.assertEqual(''.join(''.join(lines).split()),text.replace(' ',''))
        a=np.array(layer)
        self.assertLessEqual(a[paper==0,3].max(),100)
        for c in set(colors):self.assertTrue((np.abs(a[:,:,:3].astype(int)-c).max(2)<15).any())

    def test_horizontal_dialogue_beats_source_columns(self):
        from unittest.mock import patch
        for words,sizes in [(('바람이','시원해','좋아!'),(22,22,25)),
                            (('바람이','정말','시원해!'),(52,18,18))]:
            rows=[dict(box=(108-j*45,12,130-j*45,182),em=em,role='dialogue',
                       flow='columns',auto_margin=True,speech=1,surface='plain',
                       ko=t,ink=('#cf1206' if j==0 else '#101010'))
                  for j,(t,em) in enumerate(zip(words,sizes))]
            tile=Image.new('RGB',(150,235),'white')
            balloon=SimpleNamespace(rect=(0,0,*tile.size),tile=tile,
                mask=Image.new('L',tile.size,255),members=[0,1,2])
            overlays=[(Image.new('RGBA',tile.size,'black'),(0,0))]
            staged=SimpleNamespace(candidates={id(tile):(tile,overlays)})
            with patch.object(ct,'upright',side_effect=AssertionError('stacked speech')):
                ct.arrange(balloon,rows,staged)
            info=rows[0]['contour_layout']
            self.assertEqual(info['direction'],'horizontal')
            self.assertEqual(''.join(info['lines']).replace(' ',''),''.join(words))
            rgb=np.asarray(overlays[0][0])
            y,x=np.where((rgb[:,:,0]>160)&(rgb[:,:,1]<50)&(rgb[:,:,3]>160))
            self.assertGreater(np.ptp(x),2*np.ptp(y))

    def test_short_reaction_does_not_erase_or_cross_a_frame(self):
        for scale in (1,2):
            style=dict(ko='우와！',ink='#111111',role='dialogue',auto_margin=True,
                       em=20,flow='columns',speech=5,surface='plain')
            page=Image.new('RGB',(150*scale,110*scale),'yellow')
            ImageDraw.Draw(page).line((99*scale,0,99*scale,109*scale),fill='black',width=scale)
            before=page.tobytes()
            q,layer,layout=ct.speech_room(page,tuple(i*scale for i in (49,8,75,95)),
                        style,[(0,0,36*scale,110*scale)],scale)
            self.assertEqual(layout['lines'],['우와！'])
            x,y,r,b=layer.getbbox()
            self.assertGreaterEqual(x+q[0],36*scale)
            self.assertLessEqual(r+q[0],99*scale)
            self.assertGreater(r-x,b-y)
            self.assertEqual(page.tobytes(),before)

    def test_independent_column_not_a_balloon(self):
        style=dict(role='caption',auto_margin=True,flow='columns',ko='안내 표지',
                   source='案内表示',em=22,vertical=False)
        self.assertTrue(ct.independent_column(style,31,100))
        self.assertTrue(ct.independent_column(dict(style,_output_scale=2),62,200))
        self.assertFalse(ct.independent_column(dict(style,role='dialogue',speech=3),31,100))
        self.assertFalse(ct.independent_column(dict(style,flow='horizontal'),31,100))
        self.assertFalse(ct.independent_column(dict(style,auto_margin=False),31,100))
        self.assertFalse(ct.independent_column(style,110,130))

    def test_shared_axis_in_uneven_balloon(self):
        import balloon_text as bt
        words=['오늘은 날씨가 좋아!', '가까운 공원에서', '같이 산책할까?']
        rows=[dict(ko=s,ink=c,em=22) for s,c in zip(words,['#E00000','#050505','#0055EE'])]
        safe=np.ones((206,310),bool)
        safe[118:,:170]=False
        safe[:55,252:]=False
        layer,info=bt.paragraph(rows,safe)
        self.assertEqual(''.join(info['lines']).replace(' ',''),''.join(words).replace(' ',''))
        a=np.array(layer)
        self.assertFalse((a[~safe,3]>90).any())
        for c in ((224,0,0),(5,5,5),(0,85,238)):
            self.assertTrue((np.abs(a[:,:,:3].astype(int)-c).max(2)<10).any())
        active=(a[:,:,3]>100).any(1)
        spans=np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)
        self.assertEqual(len(spans),len(info['lines']))
        for t,b in spans:
            cols=np.where((a[t:b,:,3]>100).any(0))[0]
            self.assertLess(abs(.5*(cols[0]+cols[-1])-info['axis']),3.5)
        self.assertLessEqual(np.abs(np.diff(spans[:,0])-info['leading']).max(),2)

    def test_separate_balloons_and_manual_rows(self):
        import balloon_text as bt
        from letter_pass import LetterPass
        page=Image.new('RGB',(250,166),'white')
        draw=ImageDraw.Draw(page)
        draw.line((124,0,124,165),fill='black',width=2)
        rows=[dict(box=(x,28,x+64,137),ko=s,em=22,ink='#101010',
                   role='dialogue',auto_margin=True,flow='columns',speech=7,surface='plain')
              for x,s in [(151,'창밖에'),(39,'눈이 내려!')]]
        slots=[(a['box'],i,a) for i,a in enumerate(rows)]
        stage=LetterPass(None)
        self.assertFalse(bt.reflow(page,rows,[],stage,[],[],slots,1))
        self.assertEqual(len(slots),2)
        draw.line((124,0,124,165),fill='white',width=2)
        self.assertFalse(bt.reflow(page,rows,[(123,0,126,166)],stage,[],[],slots,1))
        rows[0]['auto_margin']=False
        self.assertFalse(bt.reflow(page,rows,[],stage,[],[],slots,1))
        rows[0]['auto_margin']=True
        groups=bt.reflow(page,rows,[],stage,[],[],slots,1)
        self.assertEqual(len(groups),1)
        self.assertEqual(len(stage.overlays),1)
        self.assertFalse(slots)
        self.assertEqual(rows[0]['contour_layout'],rows[1]['contour_layout'])

    def test_reaction_stays_a_separate_line(self):
        import balloon_text as bt
        from letter_pass import LetterPass
        page=Image.new('RGB',(236,172),'#FFFF48')
        rows=[dict(box=(x,24,x+31,134),ko=s,em=23,ink='#101010',
                   role='dialogue',auto_margin=True,flow='columns',speech=sp,surface='plain')
              for x,s,sp in [(166,'와!',9),(112,'별이',10),(51,'쏟아진다!',10)]]
        final=[(rows[0]['box'],0,rows[0])]
        stage=LetterPass(None)
        stage.overlays.append((Image.new('RGBA',(80,100),'black'),(47,32)))
        groups=bt.reflow(page,rows,[],stage,[(SimpleNamespace(members=[1,2]),0)],final,[],1)
        self.assertEqual(groups[0][0],[0,1,2])
        self.assertEqual(rows[0]['contour_layout']['lines'][0],'와!')
        self.assertEqual(len(stage.overlays),1)
        self.assertFalse(final)

    def test_tall_names(self):
        parts=[dict(ko=t,ink='#DD2200',em=25) for t in ('기초과학과','우주과학','자료실')]
        p=np.ones((171,121),bool)
        layer,em,lines=ct.upright(parts,p,800)
        self.assertGreaterEqual(em,22)
        self.assertEqual(lines,[r['ko'] for r in parts])
        self.assertEqual(layer.size,(121,171))
        self.assertIsNone(ct.upright(parts,~p,800))

    def test_avoid_illustration(self):
        for scale in (1,2):
            im=Image.new('RGB',(70*scale,110*scale),'white')
            ImageDraw.Draw(im).rectangle((41*scale,12*scale,60*scale,90*scale),fill='orange')
            layer=Image.new('RGBA',(36*scale,78*scale),'black')
            stage=SimpleNamespace(overlays=[(layer,(22*scale,8*scale))])
            row={'box':(6,7,62,101)}
            column_flow.place_on_clean(im,stage,[(0,0)],[row],[],scale)
            tile,(x,y)=stage.overlays[0]
            self.assertLessEqual(x+tile.width,41*scale)
            self.assertGreaterEqual(x,6*scale)

    def test_stripe_direction(self):
        y,x=np.indices((120,145))
        src=np.where((((x-y)%31)<8)[:,:,None],[255,255,255],[204,229,245]).astype('uint8')
        mark=(x>=48)&(x<96)&(y>=26)&(y<91)&(x%12<4)
        raw=src.copy()
        raw[mark]=(205,18,18)
        dst=src.copy()
        dst[mark]=(204,229,245)
        canvas=Image.fromarray(dst)
        style=dict(ink='#CD1212',box=(47,25,96,92))
        guard=(48,28,55,40)
        so.stripes(Image.fromarray(raw),canvas,style,[guard])
        self.assertIn('stripe_angle',style)
        result=np.array(canvas)
        self.assertTrue(np.array_equal(result[28:40,48:55],dst[28:40,48:55]))
        mae=lambda a:np.abs(a.astype(int)-src)[mark].mean()
        self.assertLess(mae(result),mae(dst)*.6)

    def test_emphasis_fringe(self):
        im=Image.new('RGB',(50,50),'white')
        d=ImageDraw.Draw(im)
        d.rectangle((12,10,16,40),fill='#FFCCCC')
        d.rectangle((13,10,15,40),fill='#FF0000')
        im.putpixel((16,22),(203,203,255))
        clean=im.copy()
        ImageDraw.Draw(clean).rectangle((13,10,15,40),fill='white')
        a=dict(box=(10,10,18,40),emphasis=[['강조','#FF0000']])
        so.emphasis_edge(im,clean,a,[(12,22,13,23)])
        self.assertEqual(clean.getpixel((12,22)),im.getpixel((12,22)))
        self.assertEqual(clean.getpixel((16,22)),im.getpixel((16,22)))
        self.assertEqual(clean.getpixel((12,21)),(255,255,255))

    def test_balloon_corner(self):
        im=Image.new('RGB',(230,210),'yellow')
        ImageDraw.Draw(im).ellipse((10,10,210,190),fill='white',outline='black',width=3)
        clean=im.copy()
        for y in range(152,170):
            for x in range(167,184):
                if im.getpixel((x,y))==(0,0,0):clean.putpixel((x,y),(255,255,0))
        a=dict(box=(40,35,181,164),em=24)
        self.assertNotEqual(im.tobytes(),clean.tobytes())
        so.connected_art(im,clean,a,[])
        self.assertEqual(im.tobytes(),clean.tobytes())

    def test_linework(self):
        im=Image.new('RGB',(100,165),'white')
        d=ImageDraw.Draw(im)
        d.line((4,82,37,82),fill='black',width=2)
        d.line((4,0,4,164),fill='black',width=3)
        d.rectangle((45,48,56,65),fill='black')
        clean=im.copy()
        ImageDraw.Draw(clean).rectangle((31,20,65,133),fill='white')
        a=dict(box=(31,20,65,133),em=16)
        so.connected_art(im,clean,a,[])
        self.assertEqual(clean.getpixel((36,82)),im.getpixel((36,82)))
        self.assertEqual(clean.getpixel((50,50)),(255,255,255))

    def test_guard_extends_to_full_object(self):
        im=Image.new('RGB',(120,110),'white')
        ImageDraw.Draw(im).ellipse((47,34,80,67),fill='orange',outline='black',width=6)
        clean=Image.new('RGB',im.size,'white')
        so.ornament(im,clean,dict(_pen=True,auto_margin=True),(47,34,67,67),[])
        self.assertEqual(im.tobytes(),clean.tobytes())

    def test_columns_preserve_quotes_and_keep_out_of_art(self):
        import pen_blocks
        page=Image.new('RGB',(128,240),'white')
        ImageDraw.Draw(page).rectangle((68,124,120,224),fill='blue')
        rows=[dict(box=(x,12,x+30,201),ko=word,ink='#171A18',_pen=True,
                   face='brush',em=20,role='text',style_group=3,vertical=True,
                   auto_margin=True,flow='columns',surface='plain')
              for x,word in [(76,'「지금'),(46,'무슨 생각을'),(16,'하고 있어요?」')]]
        overlays=[(Image.new('RGBA',(12,12)),(a['box'][0],12)) for a in rows]
        stage=SimpleNamespace(overlays=list(overlays))
        pens=[(i,i) for i in range(3)]
        self.assertFalse(pen_blocks.reflow(page,rows,[(10,30,124,33)],stage,pens,1))
        self.assertEqual(stage.overlays,overlays)
        self.assertTrue(pen_blocks.reflow(page,rows,[],stage,pens,1))
        lines=rows[0]['contour_layout']['lines']
        self.assertEqual(''.join(''.join(lines).split()),'「지금무슨생각을하고있어요?」')
        layer,(x,y)=stage.overlays[0]
        self.assertLess(y+layer.height,124)
        rows[2]['ink']='#FF0000'
        self.assertFalse(pen_blocks.groups(rows,range(3)))

    def test_white_halo_requires_white_balloon(self):
        import balloon_text as bt
        from letter_pass import LetterPass
        rows=[dict(box=(x,28,x+64,137),ko=s,em=22,ink='#101010',outline=outline,
                   role='dialogue',auto_margin=True,flow='columns',speech=7,surface='plain')
              for x,s,outline in [(151,'왜?','#FFFFFF'),(39,'눈이 내려!','')]]
        slots=[(a['box'],i,a) for i,a in enumerate(rows)]
        stage=LetterPass(None)
        tinted=Image.new('RGB',(250,166),'#fff2cd')
        self.assertFalse(bt.reflow(tinted,rows,[],stage,[],[],slots,1))
        self.assertTrue(bt.reflow(Image.new('RGB',tinted.size,'white'),rows,[],stage,[],[],slots,1))

    def test_paper_grain_respects_fixed_boxes(self):
        import backing_repair
        arr=np.random.default_rng(4).integers(142,168,(96,100),dtype='uint8')
        src=Image.fromarray(arr).convert('RGB')
        dst=src.copy()
        ImageDraw.Draw(src).rectangle((15,19,22,68),fill='black')
        ImageDraw.Draw(dst).rectangle((15,19,22,68),fill=(160,160,160))
        rows=[dict(_pen=True,angle=-10,auto_margin=True,surface='art',box=(4,4,44,79))]*4
        fixed=(0,0,100,40)
        before=dst.copy()
        backing_repair.fibre(src,dst,rows,[fixed])
        self.assertEqual(dst.crop(fixed).tobytes(),before.crop(fixed).tobytes())
        self.assertGreater(np.std(np.asarray(dst)[42:66,16:21]),1)

    def test_vertical_signature_stays_inside_paper(self):
        panel=Image.new('RGB',(36,140),'#FFDECA')
        ImageDraw.Draw(panel).rectangle((6,0,35,124),fill='white')
        a=dict(auto_margin=True,surface='plain')
        rect=ct.signature(panel,(10,10,46,150),a,1)
        self.assertGreater(rect[0],15)
        self.assertLess(rect[3],135)
        self.assertIsNone(ct.signature(panel,(10,10,46,150),dict(a,auto_margin=False),1))

    def test_ring_only_repairs_occluded_sector(self):
        import backing_repair
        pic=Image.new('RGB',(520,370),'white')
        draw=ImageDraw.Draw(pic)
        draw.ellipse((205,72,415,282),fill='#FFF0C4',outline='#884800',width=5)
        draw.rectangle((192,157,221,198),fill='black')
        page=pic.copy()
        ImageDraw.Draw(page).rectangle((192,157,221,198),fill='white')
        a=dict(box=(8,125,235,228),role='text',surface='plain',angle=4,outline='#FFFFFF')
        saved=page.copy()
        backing_repair.open_ring(pic,page,a,[(190,170,220,180)])
        self.assertGreater(a.get('arc_pixels',0),0)
        self.assertEqual(page.crop((190,170,220,180)).tobytes(),saved.crop((190,170,220,180)).tobytes())
        self.assertEqual(page.crop((230,0,520,370)).tobytes(),saved.crop((230,0,520,370)).tobytes())

    def test_manual_positions(self):
        self.assertIsNone(ct.narrow(dict(role='dialogue',ko='도착',auto_margin=False),22,90))
        a=dict(role='title',ink='#AA2233',auto_margin=False,box=(7,20,60,42),ko='시험',source='試験')
        im=Image.new('RGB',(100,90),'white')
        copy=im.copy()
        so.reconcile(im,copy,[a],[],{})
        self.assertEqual(im.tobytes(),copy.tobytes())


if __name__=='__main__':unittest.main()
