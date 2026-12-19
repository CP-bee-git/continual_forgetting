import pymupdf as f
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parents[2]/'报告';d=f.open(next(root.glob('ABCDF五域回放_程序重建.pdf')));pdir=Path(__file__).parent/'排版预览';pdir.mkdir(exist_ok=True)
for i,p in enumerate(d):
 print(i+1,len(p.get_text()),p.get_text()[:23].strip(),p.get_text()[-23:].strip(),round(max((b[3] for b in p.get_text('blocks')),default=0)))
 pm=p.get_pixmap(matrix=f.Matrix(1.1,1.1));im=Image.frombytes('RGB',(pm.width,pm.height),pm.samples);im.save(pdir/f'{i+1}.png');
 if i%4==0: sheet=Image.new('RGB',(2*443,2*624),'#cccccc')
 im.thumbnail((441,622));sheet.paste(im,((i%2)*443,((i%4)//2)*624));sheet.save(pdir/f'page{i//4}.png')
