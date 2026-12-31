# 한눈에 포함된 한글 글꼴

한눈은 이 폴더의 글꼴을 직접 읽습니다. Windows에는 설치하지 않습니다. 원본 TTF 파일은 수정하지 않았습니다.

| 배포처 | 글꼴 종류 | TTF 파일 | 굵기별 선택지 |
| --- | ---: | ---: | ---: |
| Google Fonts | 38 | 64 | 92 |
| 네이버 클로바 나눔손글씨 | 107 | 107 | 107 |
| 합계 | 145 | 171 | 199 |

가변 글꼴은 목록에 등록한 굵기마다 선택지 하나로 계산했습니다. 126종은 현대 한글 완성형 11,172자를 모두 포함합니다. 나머지 19종은 일부 음절을 지원합니다.

## Google Fonts

[Google Fonts 저장소의 고정 버전](https://github.com/google/fonts/tree/99c71a05dd6b9e1224bd42d3ecef52ad91f72f65/ofl)에서 한국어를 지원하는 SIL Open Font License 1.1 글꼴을 가져왔습니다. 원본 글꼴과 라이선스, 메타데이터 파일의 Git 객체 ID를 해당 버전과 대조했습니다.

각 글꼴의 저작권 표시와 라이선스 전문은 해당 `ofl` 하위 폴더의 `OFL.txt`에 있습니다. `METADATA.pb`에는 배포 메타데이터가, [manifest.json](manifest.json)에는 파일별 출처와 SHA-256 값이 있습니다.

## 네이버 클로바 나눔손글씨

[네이버 한글한글 아름답게](https://hangeul.naver.com/font)의 [클로바 나눔손글씨 원본 압축 파일](https://hangeul.naver.com/hangeul_static/webfont/zips/clova-all.zip)을 사용했습니다. 네이버는 클로바 나눔손글씨에 나눔글꼴과 동일한 저작권 규정을 적용합니다. [네이버 공식 라이선스](https://help.naver.com/service/30016/contents/18088?osType=PC&lang=ko)와 저작권 안내를 [naver/LICENSE.txt](naver/LICENSE.txt)에 수록했습니다.

포함된 107개 파일의 글꼴 내장 저작권 표시는 다음과 같습니다.

> Copyright © 2019 NAVER Corporation. All rights reserved. Font created by CLOVA AI OCR Team.

압축 파일의 각 항목은 CRC-32로 검사했습니다. [hand.json](hand.json)에는 원본 파일명, 저작권 표시, 직접 계산한 SHA-256 값이 있습니다. 압축 파일 109개 글꼴 중 동화또박과 하나손글씨는 이 프로그램의 Pillow와 FreeType으로 렌더링할 때 `too many function definitions` 오류가 발생해 제외했습니다.

## 재배포 시 참고

글꼴과 함께 해당 저작권 안내 및 라이선스 전문을 포함하세요. 글꼴 자체를 단독으로 판매할 수 없습니다. 자세한 조건은 각 배포처의 동봉 라이선스 및 [SIL Open Font License 1.1 원문](https://openfontlicense.org/open-font-license-official-text/)을 참고하세요.
