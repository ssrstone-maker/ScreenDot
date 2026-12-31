"""Local-only inventory, checked imports and interruptible model installation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile
from install import setup_models as sources
import cpu_runtime as cpu

from screen_paths import MODELS as ROOT
META = json.loads((sources.ROOT/'install/model_sizes.json').read_text('utf8'))
PACKS = {'light': sources.LIGHT, 'precise': sources.LIGHT | sources.PRECISE,
         'restore': sources.EXTRA, 'hand': sources.HAND}
RUNTIME = 'runtime/llama-b13363/'
CPU = 'runtime/intel-openmp-2025.3.0/'
if cpu.MANAGED:
    for mode in ('light','precise'):
        PACKS[mode] = {cpu.ARCHIVE: cpu.SOURCE, **PACKS[mode]}
    META[cpu.ARCHIVE] = [32083814,cpu.MEMBERS]
PACKS['ocr']={k:v for k,v in sources.LIGHT.items() if not k.startswith('models/mt/')}
PACKS['context']=PACKS['ocr'] | sources.PRECISE
ALTERNATE = {'models/ocr/encoder_model_quantized.onnx': 87007436,
             'models/ocr/decoder_model_quantized.onnx': 29643116}


def files(mode):
    for name, (_, sha) in PACKS[mode].items():
        if name == cpu.ARCHIVE:
            for member,(size,checksum) in cpu.MEMBERS.items():
                yield CPU+Path(member).name,size,checksum,name
        elif name.endswith('.zip'):
            for member, (size, checksum) in META[name][1].items():
                yield RUNTIME+member, size, checksum, name
        else:
            yield name, META[name][0] if name in META else None, sha, name


def present(path, name, size):
    try:
        n = path.stat().st_size
        return path.is_file() and n > 0 and (size is None or n in (size, ALTERNATE.get(name)))
    except OSError:
        return False


def inventory(mode, root=None):
    root = root or ROOT
    missing = []
    downloads = {}
    extra = 0
    for name, size, _, package in files(mode):
        if present(root/name, name, size):
            continue
        missing.append(name)
        if name != package:
            extra += size
            if present(root/package, package, META[package][0]):
                continue
        downloads[package] = META[package][0] if package in META else (
            40_000_000 if package.endswith('.onnx') else 250_000)
    return missing, sum(downloads.values()), extra+sum(downloads.values())


def pretty(n):
    if n >= 1_000_000_000:
        return f'{n/1_000_000_000:.2f} GB'
    return f'{(n+999999)//1000000:,} MB'


class Stopped(Exception):
    pass


class Install:
    def __init__(self, mode, progress, stop, root=None):
        self.root = root or ROOT
        self.mode = mode
        self.progress = progress
        self.stop = stop
        self.steps = list(files(mode))
        self.done = 0
        self.total = sum(n or 0 for _,n,_,_ in self.steps) or 1

    def check(self):
        if self.stop():
            raise Stopped()

    def report(self, phase, name, amount=0):
        self.check()
        self.progress(min(99, int(100*(self.done+amount)/self.total)),
                      phase+'   '+Path(name).name)

    def validate(self, path, name, sha):
        h = hashlib.sha256()
        with path.open('rb') as f:
            while data := f.read(4*1024*1024):
                self.check()
                h.update(data)
        value = h.hexdigest()
        if value != sha and sources.OTHER.get(value) != name:
            raise ValueError(f'{name} 파일이 배포본과 다릅니다. 기존 파일은 덮어쓰지 않았습니다.')

    def download(self, target, url, name):
        curl = Path(os.environ['SystemRoot'])/'System32/curl.exe'
        command = [str(curl), '--disable', '--proto', '=https', '--proto-redir', '=https',
                   '-fLs', '--retry', '2', '--connect-timeout', '20', '--speed-limit', '1000',
                   '--speed-time', '90', '-o', str(target), url]
        with subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as job:
            try:
                while job.poll() is None:
                    try:
                        job.wait(.25)
                    except subprocess.TimeoutExpired:
                        n = target.stat().st_size
                        self.report('받는 중  '+pretty(n), name, n if not name.endswith('.zip') else 0)
                if job.returncode:
                    raise ValueError(f'{name} 다운로드 실패 ({job.returncode}). 인터넷 연결과 남은 공간을 확인하세요.')
            finally:
                if job.poll() is None:
                    job.kill()
                    job.wait()

    def put(self, name, sha, *, stream=None, url=None):
        dest = self.root/name
        if not dest.resolve().is_relative_to(self.root.resolve()):
            raise ValueError('설치 폴더 바깥을 가리키는 경로가 있습니다.')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix='.part', delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            if stream is not None:
                with temp.open('wb') as f:
                    while data := stream.read(4*1024*1024):
                        self.check()
                        f.write(data)
            else:
                self.download(temp, url, name)
            self.report('파일 검증', name)
            self.validate(temp, name, sha)
            self.check()
            if dest.exists():
                raise ValueError('다른 설치가 감지됐습니다. 설치 상태를 다시 확인하세요.')
            temp.rename(dest)
        finally:
            temp.unlink(missing_ok=True)

    def run(self, action, source=None):
        # Never run a program or read a configuration from the selected folder.
        if action not in ('check','install','import'):
            raise ValueError('지원하지 않는 설치 방식입니다.')
        if action == 'import':
            if not source or source.resolve() == self.root.resolve():
                raise ValueError('이전 버전의 폴더를 선택하세요.')
            if not any((source/n).is_file() for n,_,_,_ in self.steps):
                raise ValueError('이 폴더에서 해당 모델을 찾지 못했습니다.')
        archives = set()
        for name, size, sha, package in self.steps:
            self.report('설치 파일 확인', name)
            dest = self.root/name
            if dest.exists():
                self.validate(dest, name, sha)
            elif action == 'check':
                raise ValueError(f'{name} 파일이 없습니다. 설치를 눌러 보완하세요.')
            elif action == 'import':
                old = source/name
                if old.is_file() and old.resolve().is_relative_to(source.resolve()):
                    self.report('이전 설치에서 복사', name)
                    with old.open('rb') as f:
                        self.put(name, sha, stream=f)
            else:
                url, checksum = PACKS[self.mode][package]
                if name == package:
                    self.put(name, sha, url=url)
                else:
                    archive = self.root/package
                    if package not in archives:
                        if archive.exists():
                            self.validate(archive, package, checksum)
                        else:
                            self.put(package, checksum, url=url)
                        archives.add(package)
                    with ZipFile(archive) as z:
                        members = cpu.MEMBERS if package == cpu.ARCHIVE else z.namelist()
                        member = next(m for m in members if Path(m).name == Path(name).name)
                        with z.open(member) as f:
                            self.put(name, sha, stream=f)
            self.done += size or 0
        self.check()
        return inventory(self.mode,self.root)[0]
