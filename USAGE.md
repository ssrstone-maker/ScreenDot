# 스크린닷 이용 안내

Small Lizard Studio 제작

## 이미지와 번역 결과

사용 권한이 있는 자료를 화면에서 읽고 번역하는 도구입니다. 번역을 저장해도 원본을 공개하거나 재배포할 권한이 새로 생기지는 않습니다. 번역 결과를 게시하기 전에 원저작물과 글꼴 등의 권한을 확인하세요. 서명, 출처, 저작권 표시가 정확히 남아 있는지도 확인하세요.

## PC 모델과 비영리 조건

경량 번역과 기본 정밀 번역은 Meta NLLB-200의 [변환본](https://huggingface.co/JustFrederik/nllb-200-distilled-600M-ct2-int8)을 사용합니다. [원본](https://huggingface.co/facebook/nllb-200-distilled-600M)은 연구용으로 공개됐으며 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.ko)입니다. 상업적 목적의 사용에는 별도 허락이 필요합니다.

**설정 → 비영리 모델 사용 설정**에서 NLLB를 끌 수 있습니다. 기본값은 켬입니다. 켜면 설치한 NLLB가 정밀 번역과 API 번역의 누락 보완에도 사용될 수 있습니다. 끄면 경량 번역을 쓸 수 없고, 정밀 번역은 Qwen으로 처리합니다. 전체 API는 PC 모델이 없어도 사용할 수 있습니다. 끄는 것만으로 다른 모든 자료의 상업적 이용이 허용되지는 않습니다.

NLLB를 끈 상태에서는 앱의 **PC 모델**에서 문자 인식만 받거나 NLLB를 제외하고 정밀 번역을 설치할 수 있습니다. 다른 모델의 조건과 출처는 MODEL_NOTICES.md를 확인하세요.

## 외부 전송

- PC 번역은 사용자의 컴퓨터에서 처리합니다. 설치용 파일을 받는 동안 인터넷이 필요합니다.
- API 문자 번역은 확인한 문구와 필요한 사전 정보를 OpenAI로 보냅니다. API 합성은 제외한 영역까지 보이는 원본 이미지를 전송합니다. 전체 번역에서는 판독 후보와 일부 확대 이미지도 전송할 수 있습니다.
- 개인 정보와 민감한 부분은 먼저 잘라 내거나 가려 주세요. 전송할 권한이 없는 자료에는 API를 사용하지 마세요.
- 본인 키로 사용료가 발생합니다. 전송 전 예상액과 [OpenAI 데이터 처리 안내](https://developers.openai.com/api/docs/guides/your-data/)를 확인하세요. 앱의 응답 저장 설정을 꺼도 제공자의 보안 기록은 남을 수 있습니다.

## 외부 소프트웨어

- Qt, PySide6, Shiboken 6.8.3을 LGPL v3로 사용합니다. 사용자는 호환되는 라이브러리로 교체하고 수정 내용을 디버깅하기 위해 역분석할 수 있습니다. [Qt 원본 소스](https://download.qt.io/archive/qt/6.8/6.8.3/single/)와 [PySide6 및 Shiboken 원본 소스](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.8.3-src/)를 무료로 받을 수 있습니다. 라이선스 전문은 배포본의 LGPL-3.0.txt와 GPL-3.0.txt를 참고하세요.
- Noto Sans KR은 Adobe 저작권 표시와 SIL OFL 1.1 전문을 fonts/ofl/notosanskr/OFL.txt에 포함합니다.
- Microsoft DirectML 1.15.4는 Windows용 구성 요소입니다. DirectML-LICENSE.txt와 DirectML-ThirdPartyNotices.txt를 확인하세요.
- [Microsoft Visual C++ x64](https://learn.microsoft.com/ko-kr/cpp/windows/latest-supported-vc-redist)는 사용자 PC에 설치한 실행 환경을 사용합니다. NumPy에서 요구하는 이름으로 해당 컴퓨터의 msvcp140.dll 사본을 프로그램 내부에 준비합니다.
- NLLB를 설치할 때 CPU 연산에 필요한 Intel OpenMP는 [Intel의 PyPI 배포본](https://pypi.org/project/intel-openmp/2025.3.0/)에서 직접 받습니다. [Intel 이용 약관](https://www.intel.com/content/www/us/en/developer/articles/license/end-user-license-agreement.html)을 먼저 확인하세요. 원문과 제3자 고지는 모델 폴더의 runtime/intel-openmp-2025.3.0에 보관됩니다.
- 다른 구성 요소의 고지는 배포본의 licenses와 runtime 폴더를 확인하세요. 구성 요소별 사용 조건은 각 권리자의 약관을 따릅니다. 설치하거나 실행한 폴더를 그대로 공유하지 마세요. 모델과 실행 파일, 설정이 포함될 수 있습니다.
