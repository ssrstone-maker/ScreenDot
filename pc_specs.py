"""Local-only Windows hardware checks shared by setup and the desktop app."""
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class Profile:
    title: str
    threads: int
    ram: int
    recommended_threads: int
    recommended_ram: int
    cuda: bool = False

    def describe(self):
        gpu = 'NVIDIA CUDA 12.4 · 전용 8GB / 권장 12GB' if self.cuda else '내장 그래픽 가능'
        return (f'{self.title}  ·  {gpu}\n'
                f'  최소 CPU {self.threads}스레드 / RAM {self.ram}GB'
                f'    권장 CPU {self.recommended_threads}스레드 / RAM {self.recommended_ram}GB')


# Operational guidance for a single image. CPU and RAM are estimates.
PROFILES = {
    'light': Profile('내 PC · 경량 / PC 문자 인식 + API 글 번역', 4, 8, 8, 16),
    'precise': Profile('내 PC · 정밀 / 손글씨', 4, 16, 8, 32, True),
    'api': Profile('전체 API 번역·합성', 2, 4, 4, 8),
    'restore': Profile('AI 배경 복원 추가', 4, 8, 8, 16),
}
MIN_VRAM = 8
RECOMMENDED_VRAM = 12


@dataclass(frozen=True)
class Machine:
    threads: int
    ram: int
    gpu: str = ''
    vram: int = 0  # MiB
    cuda: int = 0
    pci: str = ''

    def summary(self):
        gpu = (f'{self.gpu} · 전용 {self.vram/1024:.1f}GB · CUDA {self.cuda//1000}.{self.cuda%1000//10}'
               if self.gpu else 'CUDA0 확인 불가 (NVIDIA GPU 또는 드라이버 확인)')
        return (f'CPU {self.threads or "?"}스레드 · RAM 약 {self.ram or "?"}GB\n{gpu}')


def cuda_device():
    """Read CUDA0 as used by llama-server. Avoid summing VRAM on multiple GPUs."""
    driver = C.WinDLL('nvcuda.dll', winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    device, version = C.c_int(), C.c_int()
    name, pci = C.create_string_buffer(128), C.create_string_buffer(32)
    size = C.c_size_t()
    if (driver.cuInit(0) or driver.cuDeviceGet(C.byref(device), 0)
            or driver.cuDriverGetVersion(C.byref(version))
            or driver.cuDeviceTotalMem_v2(C.byref(size), device)):
        return ()
    driver.cuDeviceGetName(name, len(name), device)
    driver.cuDeviceGetPCIBusId(pci, len(pci), device)
    return (name.value.decode(errors='replace') or 'CUDA0', size.value >> 20,
            version.value, pci.value.decode(errors='replace'))


@lru_cache(1)
def machine():
    ram = C.c_ulonglong()
    gpu = ()
    if sys.platform == 'win32':
        if not C.windll.kernel32.GetPhysicallyInstalledSystemMemory(C.byref(ram)):
            ram.value = 0
            class Status(C.Structure):
                _fields_ = [('length', C.c_uint32), ('load', C.c_uint32),
                            ('total', C.c_uint64), ('remaining', C.c_uint64 * 6)]
            status = Status(C.sizeof(Status))
            if C.windll.kernel32.GlobalMemoryStatusEx(C.byref(status)):
                ram.value = status.total // 1024
        try:
            gpu = cuda_device()
        except (OSError, AttributeError):
            pass
    return Machine(os.cpu_count() or 0, round(ram.value / 2**20), *gpu)


def cuda_problem(pc):
    # Allow for the small reservation made by the display driver on 8GB boards.
    if not pc.gpu:
        return 'CUDA0을 찾지 못했습니다. NVIDIA GPU와 드라이버를 확인하세요.'
    if pc.cuda < 12040:
        return '드라이버의 CUDA 지원 버전이 12.4 미만입니다. NVIDIA 드라이버를 업데이트하세요.'
    if pc.vram < MIN_VRAM * 1024 - 256:
        return f'전용 GPU 메모리 {pc.vram/1024:.1f}GB · 정밀과 손글씨는 8GB급 이상이 필요합니다.'
    return ''


def advice(mode, pc):
    p = PROFILES[mode]
    notes = []
    if not pc.threads or pc.threads < p.threads:
        notes.append(f'CPU {p.threads}스레드 미만 또는 확인 불가')
    if not pc.ram or pc.ram < p.ram:
        notes.append(f'RAM {p.ram}GB 미만 또는 확인 불가')
    if p.cuda and not cuda_problem(pc) and pc.vram < RECOMMENDED_VRAM * 1024 - 256:
        notes.append('전용 GPU 메모리 12GB 미만 · 게임을 닫고 작은 이미지부터 사용하세요.')
    return '\n'.join(notes)


def report():
    pc = machine()
    lines = ['내 PC에서 확인한 사양', pc.summary(), '',
             '기능별 기준 · CPU와 RAM은 이미지 한 장 기준 추정치입니다.']
    for mode, p in PROFILES.items():
        lines.append(p.describe())
        reason = (cuda_problem(pc) if p.cuda else '') or advice(mode, pc)
        if reason:
            lines.append('  확인 필요 · ' + reason)
    lines.extend(['', '정밀과 배경 복원을 함께 쓸 때는 정밀 기준을 적용하세요.',
                  '자동 번역과 큰 이미지는 권장 사양 이상에서 작은 영역부터 사용하세요.',
                  '검사 결과는 설치된 모델이나 실제 번역 속도를 보장하지 않습니다.'])
    return '\n'.join(lines)


def free_vram():
    """Match CUDA0 by PCI address. No allocation or external network request."""
    pci = machine().pci
    if not pci:
        return None
    try:
        exe = Path(os.environ['SystemRoot']) / 'System32' / 'nvidia-smi.exe'
        out = subprocess.check_output([str(exe), '-i', pci, '--query-gpu=memory.free',
                                       '--format=csv,noheader,nounits'], timeout=3,
                                      creationflags=subprocess.CREATE_NO_WINDOW,
                                      stderr=subprocess.DEVNULL)
        return int(out.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def load_problem(visual):
    reason = cuda_problem(machine())
    if reason:
        return reason
    free = free_vram()
    required = 7 if visual else 6
    if free is not None and free < required * 1024:
        return (f'사용 가능한 GPU 메모리 {free/1024:.1f}GB · 모델을 불러오기 전에 '
                f'{required}GB 이상 확보하세요. 게임이나 다른 AI 프로그램을 종료하세요.')
    return ''
