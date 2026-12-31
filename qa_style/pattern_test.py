"""Compare repair with a known clean background, not an OCR confidence score."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import numpy as np
import surface

def check():
    y,x=np.indices((380,490))
    mask=np.zeros(x.shape,'uint8')
    cv.putText(mask,'AB', (132,230),cv.FONT_HERSHEY_SIMPLEX,4,1,15)
    for n,(period,angle) in enumerate([(53,.19),(69,-.3),(84,.15),(31,-.42),(17,.26)]):
        lines=((y+angle*x)%period)<period*.24
        ref=np.where(lines[...,None],[133,149,172],[25,60,85]).astype('uint8')
        src=ref.copy()
        src[mask>0]=255
        result=surface.repair(src,mask,False)
        assert np.array_equal(src[mask==0],result[mask==0])
        error=np.abs(result.astype(float)-ref)[mask>0].mean()
        print('pattern',n,'mean absolute error',round(error,2))
        yield error
if __name__=='__main__':assert max(check())<3
