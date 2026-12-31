"""Prepare NumPy's private MSVC alias on this Windows computer (ZIP only)."""
import ctypes
from pathlib import Path
import shutil
import tempfile

ALIAS = 'msvcp140-263139962577ecda4cd9469ca360a746.dll'

def prepare():
    root=Path(__file__).resolve().parent
    if not (root/'runtime/portable.txt').is_file():
        return
    folder=root/'runtime/packages/numpy.libs'
    if not folder.resolve().is_relative_to(root):raise OSError('ZIP 폴더 경로를 확인하세요.')
    buf=ctypes.create_unicode_buffer(32768)
    if not 0<ctypes.windll.kernel32.GetSystemDirectoryW(buf,len(buf))<len(buf):raise OSError('Windows 시스템 폴더 확인 실패')
    system=Path(buf.value)
    for dll in ('msvcp140','msvcp140_1','msvcp140_2','vcruntime140','vcruntime140_1'):
        ctypes.WinDLL(str(system/(dll+'.dll')),winmode=0x800)
    target=folder/ALIAS
    source=system/'msvcp140.dll'
    if target.exists():
        if target.is_symlink() or not target.is_file():raise OSError('압축을 새 폴더에 풀어 주세요.')
        if target.read_bytes()==source.read_bytes():return
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as out:
        tmp=Path(out.name)
    try:
        shutil.copyfile(source,tmp)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)

if __name__=='__main__':
    try:
        prepare()
        import numpy, cv2, onnxruntime
        from PySide6 import QtWidgets
    except (ImportError,OSError) as error:
        raise SystemExit('Microsoft Visual C++ x64 설치와 ZIP 폴더 쓰기 권한을 확인하세요.\n'+str(error))
