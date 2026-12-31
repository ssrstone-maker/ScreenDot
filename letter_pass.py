"""Separate the restored image from glyphs, including shaped and tilted labels."""
from PIL import Image, ImageChops
import numpy as np
import cv2 as cv


def limit_caption(pic, box, style, ink):
    """Stop short labels at a continuous contrasting edge of their panel."""
    l,t,r,b=box
    if not (style.get('auto_margin') and ink and max(ink)<128 and not style['angle']
            and not style['vertical'] and 8<=b-t<=26 and 2*(b-t)<=r-l<=380):
        return box
    rgb=np.asarray(pic.crop(box))
    white=rgb.min(2)>210
    for j in range(b-t-2, max(6,round(.62*(b-t)))-1,-1):
        if white[j-1].mean()<.55 or white[:j].mean()<.42:continue
        below=rgb[j:]
        if (below.min(2)<140).mean()<.94:continue
        if np.percentile(np.abs(below-np.median(below,axis=(0,1))),90)<25:
            return l,t,r,t+j
    return box


def retry_ink(tile, ink):
    """Second pass for an uncertain mask. Only sample outside matching strokes."""
    src=np.asarray(tile)
    delta=np.abs(src.astype(np.int16)-ink).max(2)
    core=delta<52
    if not .001<core.mean()<.65:return tile.copy()
    mask=cv.dilate(np.uint8(core)*255,np.ones((5,5),np.uint8))
    if mask.all():return tile.copy()
    return Image.fromarray(cv.inpaint(src,mask,3,cv.INPAINT_NS))


def place(render, panel, layer, at):
    # Standalone consumers of the layout helpers request a finished tile.
    if isinstance(render, LetterPass):
        render.stage(panel, layer, at)
    else:
        panel.paste(layer, at, layer)


class LetterPass:
    """Fit against a mask now, composite only after the page is restored.

    Candidates can still fail their geometry checks after sizing text. Only
    accepted panels are committed. State belongs to one page, never a thread
    global or the source image.
    """
    def __init__(self, fit):
        self.fit = fit
        self.candidates = {}
        self.overlays = []
        self.sealed = False

    def __call__(self, style, w, h):
        return self.fit(style, w, h)

    def stage(self, panel, layer, at):
        if self.sealed:
            raise RuntimeError('Page is sealed')
        self.candidates.setdefault(id(panel), (panel, []))[1].append((layer, at))

    def restore(self, source, page, rect, panel, mask, scale):
        if self.sealed:
            raise RuntimeError('Page is sealed')
        # A padded patch must never copy unchanged source strokes back on
        # top of a previous repair. Merge only the actual edits.
        original = source.crop(rect)
        delta = ImageChops.difference(original, panel)
        changed = Image.fromarray(np.uint8(np.any(np.asarray(delta), axis=2))*255)
        if mask is not None:
            changed = ImageChops.darker(changed, mask.convert('L'))
        page.paste(panel, rect, changed)
        _, marks = self.candidates.pop(id(panel))
        for layer, (x,y) in marks:
            if mask is not None:
                cut = mask.crop((x,y,x+layer.width,y+layer.height)).convert('L')
                layer = layer.copy()
                layer.putalpha(ImageChops.multiply(layer.getchannel('A'), cut))
            if scale != 1:
                layer = layer.resize((layer.width*scale, layer.height*scale), Image.Resampling.LANCZOS)
            self.overlays.append((layer, ((rect[0]+x)*scale, (rect[1]+y)*scale)))

    def seal(self):
        self.candidates.clear()
        self.sealed = True

    def draw(self, page):
        if not self.sealed:
            raise RuntimeError('Finish restoring the page before lettering')
        for layer, at in self.overlays:
            page.paste(layer, at, layer)
