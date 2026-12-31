"""Windows setup. The portable build already includes Python and all packages."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pc_specs
ENV = ROOT / '.venv'
PY = ENV / 'Scripts' / 'python.exe'
MODES = {'1': 'light', '2': 'precise', '3': 'api', '4': 'restore', '5': 'hand'}
PORTABLE = (ROOT / 'runtime' / 'portable.txt').is_file()


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def prepare_source():
    print('\n[1/3] 스크린닷 전용 Python 환경을 준비합니다.', flush=True)
    if not PY.is_file():
        run(sys.executable, '-I', '-X', 'utf8', '-m', 'venv', ENV)
    run(PY, '-I', '-c',
        'import sys; from pathlib import Path; '
        'sys.exit(sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != Path(".venv").resolve() '
        'or sys.version_info[:2] != (3,12) or sys.maxsize < 2**32)')
    print('[2/3] 실행에 필요한 패키지를 설치하고 검사합니다.', flush=True)
    if subprocess.run([PY, '-I', '-m', 'pip', '--version'], capture_output=True).returncode:
        run(PY, '-I', '-m', 'ensurepip', '--upgrade')
    run(PY, '-I', '-m', 'pip', 'install', '--disable-pip-version-check',
        '--only-binary=:all:', '-r', 'requirements.txt')
    run(PY, '-I', '-m', 'pip', 'check')
    run(PY, '-B', '-X', 'utf8', '-c', 'import lens, api_typeset, vision')


def install(mode):
    launch = '스크린닷 실행.cmd' if PORTABLE else 'launch.cmd'
    if not PORTABLE:
        prepare_source()
    if mode == 'api':
        print(f'전체 API는 모델이 필요 없습니다. {launch}를 열고 설정에서 키를 등록하세요.')
        return
    python = ROOT / 'runtime' / 'python.exe' if PORTABLE else PY
    step = '' if PORTABLE else '[3/3] '
    print(step+'모델을 내려받고 검사합니다. 파일이 클수록 오래 걸립니다.', flush=True)
    if PORTABLE:
        import model_store
        last=[None]
        def report(n,text):
            if last[0]!=text:
                print(n,text,flush=True)
                last[0]=text
        model_store.Install(mode,report,lambda:False).run('install')
    else:
        run(python, '-B', '-X', 'utf8', 'install/setup_models.py', mode)
    print(f'\n설치 완료 / 창을 닫고 {launch}를 더블클릭하세요.')
    print({'light': '하단에서 내 PC / 경량을 선택하세요.',
           'precise': '하단에서 내 PC / 정밀을 선택하세요. 첫 번역에서 GPU 동작을 확인하세요.',
           'hand': '일본어 전체 API 요청 전 PC에서 대조합니다. 1번 또는 2번의 검출기가 필요합니다.',
           'restore': '기존 PC 번역 모드에서 합성 방식을 AI 배경 복원으로 바꾸세요.'}[mode])


def main():
    pc = pc_specs.machine()
    print('스크린닷 번역 모델 설치 / 제작  Small Lizard Studio')
    if PORTABLE:
        print('스크린닷 포터블 / Python 설치 없이 번역 모델만 받습니다.\n'
              '처음에는 1번 경량을 권합니다. 전체 API만 사용하면 설치 없이 실행하세요.')
    print(f'스크린닷 설치 폴더  {ROOT}\n{pc.summary()}\n')
    sizes = ['모델 약 1GB', '경량 포함 약 8.4GB', '앱에서 키 등록', '1번 또는 2번 설치 후 선택']
    for (number, mode), desc in zip(MODES.items(), sizes):
        p = pc_specs.PROFILES[mode]
        print(f'{number}  {p.describe()} / {desc}')
        if p.cuda and pc_specs.cuda_problem(pc):
            print('   선택 불가 / ' + pc_specs.cuda_problem(pc))
    print('5  일본어 손글씨 대조 / 1번 또는 2번 설치 후 선택 / 약 38MB / 일본 국립국회도서관 NDLOCR-Lite')
    print('   CC BY 4.0 / 별도 모델 조건 확인 https://github.com/ndl-lab/ndlocr-lite')
    print('0  설치하지 않고 종료\n'
          '1번과 2번에는 비상업용 NLLB가 포함됩니다 (CC BY-NC 4.0).\n'
          '설치 후에는 전체 API의 누락 보완에도 쓰일 수 있습니다. NLLB 제외 설치는 앱의 비영리 모델 사용 설정을 끄고 PC 모델을 여세요.\n'
          'ZIP판은 Intel OpenMP를 Intel의 PyPI 배포본에서 받습니다. 사용 전 약관을 확인하세요.\n'
          'https://www.intel.com/content/www/us/en/developer/articles/license/end-user-license-agreement.html\n'
          'https://huggingface.co/JustFrederik/nllb-200-distilled-600M-ct2-int8\n'
          'CPU와 RAM은 한 장 기준 추정치입니다. 자세한 사양은 INSTALL.md를 확인하세요.\n'
          '설치에는 인터넷이 필요합니다. API 키 입력과 과금은 없습니다.')
    while True:
        choice = input('번호 한 개를 입력하고 Enter를 누르세요 > ').strip()
        if choice == '0':
            return 0
        if choice not in MODES:
            print('0부터 5까지의 숫자 중 하나만 입력하세요.')
            continue
        mode = MODES[choice]
        if mode == 'precise' and pc_specs.cuda_problem(pc):
            print(pc_specs.cuda_problem(pc), '1번 경량을 선택하세요.')
            continue
        warning = pc_specs.advice('light' if mode=='hand' else mode, pc)
        if warning:
            print(warning, '\n처리가 느리거나 메모리 부족으로 중단될 수 있습니다.')
            if input('계속 설치하려면 Y, 메뉴로 돌아가려면 Enter > ').strip().upper() != 'Y':
                continue
        break
    try:
        install(mode)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, (OSError,ValueError)):
            print(exc)
        retry = '번역 모델 설치.cmd' if PORTABLE else 'setup.cmd'
        print(f'설치 실패 / 위 오류와 INSTALL.md의 문제 해결 안내를 확인한 뒤 {retry}를 다시 실행하세요.')
        return 1
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit(1)
