"""Recheck uncertain horizontal Japanese lettering with the two local readers.

Only recognition crops are deskewed. The source image, erasure mask and layout
bounds remain in the application's original coordinate system.
"""
import re
import unicodedata
from difflib import SequenceMatcher

import cv2 as cv
import numpy as np


_KANA = re.compile('[ぁ-ゖァ-ヺ]')
_JAPANESE = re.compile('[ぁ-ゖァ-ヺ一-鿿]')
_TOKENS = re.compile('[A-Za-z0-9]+')
_MIXED = re.compile('[ぁ-ゖ][ァ-ヺ][ぁ-ゖ]|[ァ-ヺ][ぁ-ゖ][ァ-ヺ]')


def _key(text):
    return ''.join(unicodedata.normalize('NFKC',text).split())


def _variants(crop):
    """Measure the line's baseline after excluding separators, then read two views."""
    gray = cv.cvtColor(crop,cv.COLOR_RGB2GRAY)
    h,w = gray.shape
    if np.median(gray)<127:
        gray = 255-gray
    threshold,ink = cv.threshold(gray,0,255,cv.THRESH_BINARY_INV|cv.THRESH_OTSU)
    rules = (ink>0).mean(1)>.84
    ink[rules] = 0
    gray[rules] = 255
    if not .018 < np.mean(ink>0) < .43:
        return
    (cx,cy),(width,height),angle = cv.minAreaRect(cv.findNonZero(ink))
    if width<height:
        width,height,angle = height,width,angle-90
    if height<6 or width<1.5*height or abs(angle)>26:
        return
    if abs(angle)>2:
        matrix = cv.getRotationMatrix2D((cx,cy),angle,1.)
        matrix[:,2] += (w/2-cx,h/2-cy)
        gray = cv.warpAffine(gray,matrix,(w,h),flags=cv.INTER_CUBIC,borderValue=255)
    x,y,u,v = cv.boundingRect((gray<=threshold).astype(np.uint8))
    if v<6 or u>v*20:
        return
    gray = gray[y:y+v,x:x+u]
    margin = max(2,round(v*.14))
    gray = cv.copyMakeBorder(gray,margin,margin,margin,margin,cv.BORDER_CONSTANT,value=255)
    gray = cv.resize(gray,None,fx=64/gray.shape[0],fy=64/gray.shape[0],interpolation=cv.INTER_CUBIC)
    _,binary = cv.threshold(gray,0,255,cv.THRESH_BINARY|cv.THRESH_OTSU)
    binary = cv.erode(binary,np.ones((2,2),np.uint8))
    return cv.cvtColor(gray,cv.COLOR_GRAY2RGB),cv.cvtColor(binary,cv.COLOR_GRAY2RGB)


def _plausible(before,after):
    """Decline cross-script and identifier changes or invented additional words."""
    if not _KANA.search(after) or len(_JAPANESE.findall(after))<2:
        return False
    if _TOKENS.findall(before)!=_TOKENS.findall(after):
        return False
    if re.search(r'(.{1,3})\1{3,}',after) or abs(len(after)-len(before))>2:
        return False
    if re.findall(r'[!?%#@/]',before)!=re.findall(r'[!?%#@/]',after):
        return False
    return SequenceMatcher(None,before,after,autojunk=False).ratio()>=.55


def refine(crop,t,score,mode,read,vertical):
    """Return (text, score, fallback_used); the flag is not a font classifier.

    A score of None denotes preprocessed small print without a retained score.
    A recovered reading's score is a screening value, not a model probability.
    """
    given = score is not None
    score = float(score) if given else .9
    original = (t,score,False)
    h,w = crop.shape[:2]
    if mode not in ('자동','일본어') or not 9<=h<=500 or not 1.3*h<=w<=18*h:
        return original
    key = _key(t)
    if not 3<=len(key)<=22 or not _KANA.search(key):
        return original
    if len(_JAPANESE.findall(key))<3 or sum(map(len,_TOKENS.findall(key)))>len(key)*.4:
        return original
    # Do not reinterpret short all-katakana marks or names as sentences.
    if re.fullmatch('[ァ-ヺー・]+',key) or ('://' in key):
        return original
    odd_script = bool(_MIXED.search(key))
    if score>=.975 and not odd_script:
        return original
    views = _variants(crop)
    if not views:
        return original
    gray,binary = views
    first = vertical(gray)
    candidate = _key(first)
    if candidate==key and score>=.56:
        return original
    if not _plausible(key,candidate):
        return original

    # Reject guesses based on only one treatment of an ambiguous source. For
    # initially unreadable lines require a separate PP-OCR reading as well.
    second = _key(vertical(binary))
    if candidate!=second or (' ' in t and _TOKENS.search(key)):
        return original
    # Titles with volume numbers, dates and identifiers can look like
    # sentences to a generative reader. Require an independent check before
    # changing the adjoining proper nouns or kanji in those lines.
    kanji_changed = (_TOKENS.search(key) and
                     re.findall('[一-鿿]',key)!=re.findall('[一-鿿]',candidate))
    if score<.56 or not given or abs(len(candidate)-len(key))>1 or kanji_changed:
        others = [read(view,'japan') for view in views]
        if not any(_key(word)==candidate and conf>.73 for word,conf in others):
            return original
    if score>.92 and not odd_script:
        if SequenceMatcher(None,key,candidate,autojunk=False).ratio()<.70:
            return original
    return first,max(.68,min(score,.93)),True
