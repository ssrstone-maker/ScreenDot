"""Build the Windows installer from the same, verified files as the ZIP."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from install import build_portable as portable


def icon(target):
    # Reuse the application's own vector mark.
    os.environ['QT_QPA_PLATFORM']='offscreen'
    from PySide6.QtWidgets import QApplication
    from PIL import Image
    from dot_ui import brand
    app=QApplication.instance() or QApplication([])
    mark=brand()
    pixels=mark.toImage().convertToFormat(mark.toImage().Format.Format_RGBA8888)
    im=Image.frombytes('RGBA',(pixels.width(),pixels.height()),bytes(pixels.bits()))
    im.save(target,format='ICO',sizes=[(n,n) for n in (16,24,32,48,64,96)])


def build(trial=False):
    name=portable.NAME
    suffix='-local-QA' if trial else ''
    portable.NAME=name+suffix
    try:
        portable.build()
        bundle=ROOT/'install/dist'/(portable.NAME+'.zip')
    finally:
        portable.NAME=name
    version=portable.VERSION
    exe=bundle.with_name(f'ScreenDot-{version}-Setup-x64{suffix}.exe')
    with TemporaryDirectory(dir=bundle.parent) as tmp:
        work=Path(tmp)
        ico=work/'screendot.ico'
        icon(ico)
        payload=work/'payload.zip'
        with ZipFile(bundle) as source,ZipFile(payload,'w',compression=ZIP_DEFLATED,compresslevel=4) as archive:
            for file in source.namelist():
                entry=file.removeprefix(bundle.stem+'/')
                if entry.startswith('app/'):
                    entry=entry[4:]
                elif not entry.startswith('licenses/'):
                    continue
                if entry in ('runtime/portable.txt','install/setup_windows.py'):
                    continue
                data=source.read(file)
                if entry=='licenses/NOTICE.txt':
                    data=data.replace(b'app/runtime/',b'runtime/')
                archive.writestr(name+'/'+entry,data)
            archive.write(ico,name+'/screendot.ico')
            archive.writestr(name+'/runtime/installed.txt',version)
            archive.writestr(name+'/스크린닷 실행.cmd',b'@echo off\r\ncd /d "%~dp0" || exit /b 1\r\nstart "" "runtime\\pythonw.exe" -B -X utf8 "lens.py"\r\n')
        script=(ROOT/'install/Setup.cs').read_text('utf8')
        cs=work/'Setup.cs'
        cs.write_text(script.replace('@VERSION@',version).replace('@SHA256@',sha256(payload.read_bytes()).hexdigest()),'utf-8-sig')
        csc=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
        out=work/exe.name
        subprocess.run([str(csc),'/nologo','/target:winexe','/platform:x64','/optimize+',
            '/win32icon:'+str(ico),'/r:System.Windows.Forms.dll','/r:System.Drawing.dll',
            '/r:System.IO.Compression.dll','/r:System.IO.Compression.FileSystem.dll','/r:Microsoft.CSharp.dll',
            '/resource:'+str(payload)+',Payload','/out:'+str(out),str(cs)],check=True)
        result=subprocess.run([str(out),'--verify'],timeout=200,stderr=subprocess.PIPE,
                              env=dict(os.environ,TEMP=str(work),TMP=str(work)))
        if result.returncode:
            sys.stderr.buffer.write(result.stderr)
            result.check_returncode()
        out.replace(exe)
    exe.with_suffix('.sha256').write_text(sha256(exe.read_bytes()).hexdigest()+'  '+exe.name+'\n','ascii')
    print('Verified',exe,exe.stat().st_size)


if __name__=='__main__':
    build('--trial' in sys.argv)
