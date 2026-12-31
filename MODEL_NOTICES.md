# 스크린닷의 모델과 외부 기술

## 내려받기 전에 확인하세요

**1번 경량과 2번 정밀에는 비상업용 NLLB가 포함됩니다.**
두 메뉴 모두 설치할 때 사용자의 PC에서 [변환본](https://huggingface.co/JustFrederik/nllb-200-distilled-600M-ct2-int8)을 받습니다.
[Meta 원본](https://huggingface.co/facebook/nllb-200-distilled-600M)과 변환본의 표기는 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.ko)입니다.
상업 목적으로 사용하려면 별도 권한을 먼저 확인하세요.
공유 시 저작자 표시, 라이선스 링크, 변경 사항 표시 등 해당 조건을 지켜야 합니다.

- 정밀 모드에서도 번역 보완에 경량 모델이 쓰일 수 있습니다.
- **전체 API**에서도 경량 모델이 설치되어 있으면 누락 문구를 PC에서 보완할 수 있습니다.
- **설정 → 비영리 모델 사용 설정**에서 NLLB를 끄면 설치한 파일을 지우지 않고도 모든 번역 경로에서 NLLB 사용을 중지합니다. 이 상태에서 앱의 PC 모델 메뉴를 열면 문자 인식만 설치하거나 Qwen 정밀 번역을 따로 받을 수 있습니다. NLLB의 빈칸 보완 기능은 사용할 수 없습니다.
- 전체 API는 로컬 모델 설치 없이도 사용할 수 있습니다. API 이용료와 제공자의 조건이 별도로 적용됩니다. 다른 모델도 각각 이용 조건을 확인하세요.
- Windows 배포본은 NLLB 사용 시 필요한 CPU 실행 파일을 [Intel OpenMP 2025.3.0](https://pypi.org/project/intel-openmp/2025.3.0/)에서 직접 받습니다. Intel 실행 파일과 cuDNN은 스크린닷 배포본에 포함하지 않습니다. [사용 전 확인](https://www.intel.com/content/www/us/en/developer/articles/license/end-user-license-agreement.html)

## 설치기가 사용하는 파일

아래 조건은 연결된 프로젝트 또는 모델 카드의 표시 기준입니다.
변환본, 원본 코드, 학습 데이터의 권한은 서로 다를 수 있습니다.
정확한 다운로드 경로와 파일 해시는 [설치기](install/setup_models.py)에 있습니다.

| 용도 | 출처와 확인 범위 |
| --- | --- |
| 인쇄 글자 검출과 판독 | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE) 코드는 Apache-2.0입니다. 기존 [RapidOCR 변환본](https://www.modelscope.cn/models/RapidAI/RapidOCR) v3.4.0의 PP-OCRv4, v5를 PC에서 실행합니다. |
| 세로 글자 | [Manga OCR ONNX](https://huggingface.co/onnx-community/manga-ocr-base-ONNX) 모델 카드에 Apache-2.0이 표시됩니다. [어휘 파일 출처](https://huggingface.co/kha-white/manga-ocr-base) |
| 만화 영역 검출 | [ONNX 배포본](https://huggingface.co/mayocream/comic-text-detector-onnx)은 Apache-2.0으로 표시되며 [원본 코드](https://github.com/dmMaze/comic-text-detector)는 GPL-3.0입니다. 변환본의 표시만으로 재배포 권한을 확정할 수 없어 ZIP에 포함하지 않습니다. |
| 정밀 판독 | [Qwen3.5-9B GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) 모델 카드는 Apache-2.0입니다. 실행기는 [llama.cpp](https://github.com/ggml-org/llama.cpp) 배포 파일을 받습니다. NVIDIA 구성 요소는 별도 조건을 따릅니다. |
| 배경 복원 | [LaMa ONNX](https://huggingface.co/Carve/LaMa-ONNX) 모델 카드는 Apache-2.0입니다. 선택 설치하면 복잡한 배경 위 제목 등을 복원하는 데도 사용됩니다. |

## 일본어 손글씨 대조를 추가하는 경우

설치 메뉴 5번은 일본 국립국회도서관의 [NDLOCR-Lite 고정 버전](https://github.com/ndl-lab/ndlocr-lite/tree/339d8e458774f8f63b833135df16ccae500eb04a)에서 문자 인식용 PARSeq 384 ONNX, 문자표, 원본 README와 LICENCE를 직접 받습니다.
스크린닷 ZIP에 해당 파일이나 외부 프로젝트의 추론 코드를 포함하지 않습니다.
원본 파일을 바꾸지 않고 설치기가 각각 SHA-256을 확인합니다.

- 출처는 일본 국립국회도서관(National Diet Library, Japan)입니다. 프로그램은 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)으로 공개되어 있습니다.
- [원본 안내와 추가 조건](https://github.com/ndl-lab/ndlocr-lite/blob/339d8e458774f8f63b833135df16ccae500eb04a/README.md)을 확인하세요. 학습 모델 관련 [DINOv3 조건](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)도 안내되어 있습니다. 스크린닷은 DINOv3 기반 레이아웃 모델을 받지 않습니다.
- 참조한 [comic-text-detector](https://github.com/dmMaze/comic-text-detector)와 [manga-image-translator](https://github.com/zyddnys/manga-image-translator) 저장소의 GPL-3.0 코드를 이번 변경에 가져오지 않았습니다.

## 배포 범위

이 표에 있는 외부 추론 가중치와 llama.cpp 실행 파일은 스크린닷 Windows ZIP에 들어 있지 않습니다.
ZIP에 포함된 런타임과 글꼴 등의 고지는 ZIP의 licenses 폴더 및 동봉된 글꼴 라이선스를 확인하세요.

분할 검출은 [SAHI의 접근법](https://github.com/obss/sahi)을 참고해 독립 작성했습니다.
[SAHI의 MIT 고지](https://github.com/obss/sahi/blob/main/LICENSE)를 확인했으며 해당 라이브러리를 복사하거나 설치하지 않습니다.
BallonsTranslator, manga-image-translator, CyberAgent의 derendering-text, NDLOCR-Lite 코드나 가중치도 이번 변경에 포함하지 않았습니다.

### 누락 재검사에 참고한 자료

* [CRAFT 논문](https://arxiv.org/abs/1904.01941)의 문자 위치와 문자 간 연결을 나누어 보는 접근을 참고했습니다. 스크린닷은 원본의 획과 기울기를 직접 측정해 후보를 묶습니다.
* EasyOCR의 [낮은 신뢰도 결과 재판독](https://github.com/JaidedAI/EasyOCR/blob/master/easyocr/recognition.py)과 [문자 그룹 처리](https://github.com/JaidedAI/EasyOCR/blob/master/easyocr/easyocr.py)를 참고했습니다. [Apache 2.0 고지](https://github.com/JaidedAI/EasyOCR/blob/master/LICENSE)를 확인했습니다.

재검사 코드는 독립적으로 작성했습니다. CRAFT나 EasyOCR의 코드와 가중치를 추가로 배포하지 않습니다.

### 원문 제거와 한국어 배치에 참고한 자료

- [WACV 2023 문자 획 마스크 연구](https://openaccess.thecvf.com/content/WACV2023/papers/Du_Modeling_Stroke_Mask_for_End-to-End_Text_Erasing_WACV_2023_paper.pdf)의 획과 배경을 구분하는 접근을 참고했습니다. 기존 [OpenCV](https://opencv.org/license/)의 연결 요소 분석과 거리 변환을 사용해 별도로 구현했습니다. 논문의 모델이나 가중치는 포함하지 않습니다.
- [W3C 한국어 조판 요구사항](https://www.w3.org/TR/klreq/)에서 한국어 줄바꿈과 세로쓰기 원칙을 참고했습니다. 말풍선 폭과 단어 길이에 맞는 줄 배치 계산은 독립적으로 작성했습니다.
