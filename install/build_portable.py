"""Build with Windows x64 CPython 3.12: python install/build_portable.py.

Only tracked application files and verified distribution archives enter the ZIP.
Build artifacts go to install/dist. Reuse the verified install/package018 cache.
"""
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'install/package018'
VERSION = re.search(r"^VERSION='(\d+\.\d+\.\d+)'$", (ROOT/'lens.py').read_text('utf8'), re.M)[1]
NAME = f'ScreenDot-{VERSION}-Windows-x64'
READING_FONT = 'fonts/ofl/notosanskr/NotoSansKR[wght].ttf'
READING_LICENSE = 'fonts/ofl/notosanskr/OFL.txt'
EMBED = 'python-3.12.10-embed-amd64.zip'
NOTICES = {
    'LGPL-3.0.txt': ('https://raw.githubusercontent.com/qt/qtbase/v6.8.3/LICENSES/LGPL-3.0-only.txt',
                     'da7eabb7bafdf7d3ae5e9f223aa5bdc1eece45ac569dc21b3b037520b4464768'),
    'GPL-3.0.txt': ('https://raw.githubusercontent.com/qt/qtbase/v6.8.3/LICENSES/GPL-3.0-only.txt',
                    '8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903'),
    'CTranslate2.txt': ('https://raw.githubusercontent.com/OpenNMT/CTranslate2/v4.6.3/LICENSE',
                       '54aa79d9fe3c09e67a16dcd95b9e88676405a6ec174efda31036983cf7672ecb'),
    'SentencePiece.txt': ('https://raw.githubusercontent.com/google/sentencepiece/v0.2.1/LICENSE',
                          'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'),
}
COMMAND = '@echo off\r\nsetlocal\r\ncd /d "%~dp0app" || exit /b 1\r\n'
CREDITS = """ScreenDot portable for Windows
Python 3.12.10 https://www.python.org/downloads/release/python-31210/
See app/runtime/LICENSE.txt and the individual packages and .dist-info directories
in app/runtime/packages for copyright, license and third-party notices.

Qt, PySide6 and shiboken6 6.8.3 are used as dynamically loaded libraries under
the GNU LGPL v3. See LGPL-3.0.txt and GPL-3.0.txt here. Library replacements
and debugging of such modifications are permitted. Corresponding source:
https://download.qt.io/archive/qt/6.8/6.8.3/single/
https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.8.3-src/
https://code.qt.io/cgit/pyside/pyside-setup.git/tag/?h=v6.8.3
The portable package selects the Qt modules used by ScreenDot. Binary modules
are unmodified. See portable.lock for included distribution versions.
The wheel list records build inputs, not every file shipped. The application
omits Intel OpenMP, cuDNN, FFmpeg and MSVC redistributables. The installed
Windows VC++ runtime is required. DirectML 1.15.4 is for Windows only.
See DirectML-LICENSE.txt, DirectML-ThirdPartyNotices.txt and USAGE.md.
"""

MSVC = re.compile(r'^(?:concrt|msvcp|vcruntime|vcamp|vcomp|vccorlib)14[\w-]*\.dll$',re.I)
def excluded(name):
    f=PurePosixPath(name).name.lower()
    return bool(MSVC.fullmatch(f) or f.startswith(('libiomp','cudnn','opencv_videoio_ffmpeg','avcodec-','avformat-','ffmpeg.')))

DIRECTML = {
    'LICENSE.txt':'a05138e3a085ff60a44881eedfa58dccb03ecc1d7b1f6ae888418e8c2fec4b8d',
    'ThirdPartyNotices.txt':'2c95795c13ff48a58b6ed916f37901c23d964b5d9d601af422f17ad2172e7950',
}

def directml_notices():
    # Only Microsoft's original notice files. The actual runtime comes from
    # the separately locked ONNX Runtime wheel.
    url='https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg'
    for short,checksum in DIRECTML.items():
        name='DirectML-'+short
        path=CACHE/'notices'/name
        if not path.exists():
            pkg=CACHE/'directml-1.15.4.nupkg'
            if not pkg.exists():
                subprocess.run(['curl.exe','--disable','-fsSL','--proto','=https','--proto-redir','=https','-o',pkg,url],check=True)
            with ZipFile(pkg) as z:
                data=z.read(short)
        else:data=path.read_bytes()
        if sha256(data).hexdigest()!=checksum:raise ValueError(name)
        yield name,data


def verified(path, url, digest):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['curl.exe', '-fsSL', '--proto', '=https', '--retry', '2',
                        '-o', path, url], check=True)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected archive: {path.name}')
    return path


def wheels():
    lock = ROOT / 'install/portable.lock'
    expected = {line.split('sha256:')[1]: line.split(' ')[0] for line in lock.read_text().splitlines()}
    for attempt in range(2):
        paths = {sha256(f.read_bytes()).hexdigest(): f for f in (CACHE/'wheels').glob('*.whl')}
        if expected.keys() <= paths.keys():
            return [paths[h] for h in expected]
        if not attempt:
            subprocess.run([sys.executable, '-I', '-m', 'pip', 'download', '--require-hashes',
                            '--only-binary=:all:', '-r', lock, '--dest', CACHE/'wheels'], check=True)
    raise ValueError('Wheel checksum mismatch')


def selected(path):
    if excluded(path):return False
    if path.endswith(('.pyc', '.pyo', '.pth')) or '.data/' in path:
        return False
    if path.startswith(('onnxruntime/datasets/', 'sympy/plotting/tests/')):
        return False
    if not path.startswith('PySide6/'):
        return True
    file = path.split('/', 1)[1]
    if file.startswith('plugins/'):
        return file.startswith(('plugins/platforms/', 'plugins/styles/', 'plugins/iconengines/',
                                'plugins/imageformats/')) and not file.endswith('qpdf.dll')
    if '/' in file:
        return file.startswith('support/')
    if file.startswith('Qt'):
        return bool(re.fullmatch(r'Qt6?(Core|Gui|Widgets|Svg|Network|OpenGL|Test)\.(pyd|dll)', file))
    return file.endswith('.py') or file.startswith(('concrt', 'msvcp', 'vcruntime', 'vcomp', 'pyside6.abi3.dll'))


def application_files():
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    for name in tracked:
        if not name or name in ('verify.py', 'check.py', 'smoke.py'):
            continue
        if (('/' not in name and name.endswith('.py')) or name in (
                'install/setup_models.py', 'install/setup_windows.py', 'install/model_sizes.json', 'chevron.svg', 'lens.qss',
                'type_metrics.json', 'font_chars.json', 'fonts/manifest.json', 'fonts/hand.json',
                READING_FONT, READING_LICENSE, 'INSTALL.md', '사용 안내.txt') or name.startswith(('models/kana/', 'models/names/'))):
            yield name


def verify(target):
    # Inspect the assembled archive, not the developer's installed environment.
    seen = set()
    with ZipFile(target) as z:
        for path in z.namelist():
            if excluded(path):raise ValueError('Unapproved runtime: '+path)
            if (path.lower() in seen or not path.startswith(NAME+'/')
                    or path.lower().endswith(('.dpapi','.sqlite','.sqlite3','.db','.env','.key','.pem',
                                              '.log','.onnx','.gguf','.pyc','.jpg','.png','.jpeg'))):
                raise ValueError('Unexpected file: '+path)
            seen.add(path.lower())
            data = z.read(path)  # also checks CRC
            if any(b in data for b in (b'codex-clipboard-', b'github_pat_', b'sk-proj-', b'sk-svcacct-')):
                raise ValueError('Review for private data: '+path)
            if '/runtime/' not in path and re.search(rb'\b(?:sk-|gh[pousr]_)[a-zA-Z0-9_-]{20,}',data):
                raise ValueError('Review for private data: '+path)
        for item in ('licenses/USAGE.md','licenses/DirectML-LICENSE.txt','licenses/DirectML-ThirdPartyNotices.txt',
                     'app/cpu_runtime.py','app/windows_runtime.py','app/glyph_repair.py','app/display_ink.py',
                     '스크린닷 실행.cmd','번역 모델 설치.cmd','app/lens.py','app/runtime/pythonw.exe',
                     'app/'+READING_FONT,'app/'+READING_LICENSE,
                     'app/runtime/python.exe','app/runtime/portable.txt','app/install/setup_models.py',
                     'app/screen_paths.py','app/model_store.py','app/pc_setup.py','app/install/model_sizes.json','app/print_crosscheck.py'):
            z.getinfo(NAME+'/'+item)
        dml=NAME+'/app/runtime/packages/onnxruntime/capi/DirectML.dll'
        if sha256(z.read(dml)).hexdigest()!='b07437b62e1589805eb2345899eabd598da07cbc592ae327186d995efa689ac5':
            raise ValueError('DirectML changed: check the version and notices before packaging')
        if sha256(z.read(NAME+'/app/'+READING_FONT)).hexdigest() != '194018e6b2b293a7964f037b25c0249ce1418bc9ab3c971060a03aa57861e252':
            raise ValueError('Unexpected Korean font')


def build():
    python = verified(CACHE/EMBED, 'https://www.python.org/ftp/python/3.12.10/'+EMBED,
                      '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3')
    deps = wheels()
    for guide in ('install/portable.txt', '사용 안내.txt'):
        if not (ROOT/guide).read_text('utf8').startswith(f'스크린닷 {VERSION} 개발판'):
            raise ValueError(f'Update the version in {guide}')
    target = ROOT/'install/dist'/(NAME+'.zip')
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, 'w', compression=ZIP_DEFLATED, compresslevel=4) as z:
        def put(name, content):
            if '..' in PurePosixPath(name).parts or name.startswith('/') or '\\' in name:
                raise ValueError(name)
            z.writestr(NAME+'/'+name, content)

        put('처음 사용.txt', b'\xef\xbb\xbf'+(ROOT/'install/portable.txt').read_bytes())
        preflight=COMMAND+'if "%PROCESSOR_ARCHITECTURE%"=="x86" if exist "%SystemRoot%\\Sysnative\\cmd.exe" ( "%SystemRoot%\\Sysnative\\cmd.exe" /c ""%~f0"" & exit /b )\r\n' + (
            'for %%D in (vcruntime140 vcruntime140_1 msvcp140 msvcp140_1 msvcp140_2) do if not exist "%SystemRoot%\\System32\\%%D.dll" goto missing\r\n'
            '"runtime\\python.exe" -B -X utf8 -m windows_runtime || goto missing\r\ngoto ready\r\n:missing\r\n'
            'echo Check Microsoft Visual C++ x64 runtime and folder permissions. See INSTALL.md.\r\n'
            'echo https://aka.ms/vc14/vc_redist.x64.exe\r\npause\r\nexit /b 1\r\n:ready\r\n')
        put('스크린닷 실행.cmd', preflight+'start "" "runtime\\pythonw.exe" -B -X utf8 "lens.py"\r\n')
        put('번역 모델 설치.cmd', preflight+'chcp 65001 >nul\r\n"runtime\\python.exe" -B -X utf8 "install\\setup_windows.py"\r\n'
            'set "RESULT=%errorlevel%"\r\npause\r\nexit /b %RESULT%\r\n')
        for name in application_files():
            put('app/'+name, (ROOT/name).read_bytes())
        put('app/runtime/portable.txt', NAME)
        put('licenses/NOTICE.txt', CREDITS)
        put('licenses/USAGE.md',(ROOT/'USAGE.md').read_bytes())
        for name,data in directml_notices():put('licenses/'+name,data)
        put('licenses/MODEL_NOTICES.md', (ROOT/'MODEL_NOTICES.md').read_bytes())
        put('licenses/portable.lock', (ROOT/'install/portable.lock').read_bytes())
        for name, (url, digest) in NOTICES.items():
            put('licenses/'+name, verified(CACHE/'notices'/name, url, digest).read_bytes())
        with ZipFile(python) as src:
            for name in src.namelist():
                if excluded(name):continue
                if name == 'python312._pth':
                    put('app/runtime/'+name, 'python312.zip\r\n.\r\npackages\r\n..\r\n')
                else:
                    put('app/runtime/'+name, src.read(name))
        for wheel in deps:
            with ZipFile(wheel) as src:
                for name in src.namelist():
                    if name.endswith('/') or not selected(name):
                        continue
                    put('app/runtime/packages/'+name, src.read(name))
    verify(target)
    print(target, target.stat().st_size, sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    build()
