"""Obtain the exact CPU dependency from Intel on the user's computer only."""
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import ctypes
import os

from screen_paths import MODELS, APP

FOLDER = MODELS/'runtime/intel-openmp-2025.3.0'
ARCHIVE = 'install/downloads/intel_openmp-2025.3.0-py2.py3-none-win_amd64.whl'
SOURCE = ('https://files.pythonhosted.org/packages/79/69/05addedd727061b61a85b4fd989754edb628b5be1cd5d161727f98cf4d86/'+Path(ARCHIVE).name,
          '8ff899d01a41b92ffe0e618b221ea633127d16df726086082d381c431c31339d')
MEMBERS = {
    'intel_openmp-2025.3.0.dist-info/LICENSE.txt':
        (25224,'febfb69a5b058f55892dc7f341108a9ca29d50e9fe85723a57eebbb826436958'),
    'intel_openmp-2025.3.0.data/data/share/doc/compiler/licensing/openmp/third-party-programs.txt':
        (31578,'f8ce918fe7311ce279e68380a2e233f8a42b1cd3dda8f4c48d6de97a0255c1d7'),
    'intel_openmp-2025.3.0.data/data/Library/bin/libiomp5md.dll':
        (1614192,'982233366b0afcda1e0f55a0b134097e35b779613f54ddb69e685e6cd06b755f'),
}
MANAGED = any((APP/'runtime'/s).is_file() for s in ('installed.txt','portable.txt'))
SIZE, DIGEST = MEMBERS['intel_openmp-2025.3.0.data/data/Library/bin/libiomp5md.dll']

@lru_cache(None)
def load():
    # Source checkouts use their own pip environment. Never search PATH or
    # add user model folders to the DLL search path of unrelated libraries.
    if not MANAGED:
        return
    path = FOLDER/'libiomp5md.dll'
    if not path.is_file():
        raise ValueError('PC 모델에서 경량 또는 정밀 번역을 선택해 CPU 실행 파일을 설치하세요.')
    # Keep the handle open while loading, and verify the actual loaded module.
    with path.open('rb') as stream:
        if os.fstat(stream.fileno()).st_size != SIZE or sha256(stream.read()).hexdigest()!=DIGEST:
            raise ValueError('CPU 실행 파일이 손상되어 번역을 중지했습니다. PC 모델에서 파일을 확인하세요.')
        lib=ctypes.WinDLL(str(path.resolve()), winmode=0x800)
        buf=ctypes.create_unicode_buffer(32768)
        if not ctypes.windll.kernel32.GetModuleFileNameW(ctypes.c_void_p(lib._handle),buf,len(buf)) or not path.samefile(buf.value):
            raise ValueError('CPU 실행 파일 경로를 확인할 수 없습니다.')
        return lib
