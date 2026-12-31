from PIL import Image, ImageDraw
from vision import BASE, font, ocr, local, render
im=Image.new('RGB',(600,248),'#fff')
d=ImageDraw.Draw(im)
for i,t in enumerate(['Open settings','Please select your language.','Save changes','Close','Download','Sign in']):
    d.text((20,10+i*37),t,font=font(19,False),fill='#20283b')
rows=ocr(im,'자동',lambda a:None);print(rows);tr=local(rows,lambda s:None);print(tr);render(im,rows,tr,True).save(BASE/'install/compact.png')
