# WideFrame

겹치는 이미지 여러 장을 자동으로 정합하여 하나의 넓은 파노라마 이미지를 생성합니다.  
고수준 API(cv2.Stitcher 등) 없이 클래식 컴퓨터 비전 기법을 직접 구현했습니다.

---

## 결과 (Results & Demo)

### 📷 입력 이미지 (3장)

| 1.jpg | 2.jpg | 3.jpg |
|:-----:|:-----:|:-----:|
| ![](test_images/1.jpg) | ![](test_images/2.jpg) | ![](test_images/3.jpg) |

### 🖼️ 파노라마 정합 결과

![파노라마 결과](results/result.jpg)

### 🌐 360° PTZ 뷰어

`results/viewer.html`을 브라우저에서 열면 마우스로 드래그하여 360도로 둘러볼 수 있습니다.  
서버 없이 단독 실행 가능한 자급자족 HTML 파일입니다.

> **실행 방법:** `results/viewer.html` 파일을 크롬/엣지 등 브라우저로 바로 열기

**데모 영상:**

https://github.com/kimseoan0516/WideFrame/assets/results/ptz_demo.mp4

<video src="results/ptz_demo.mp4" controls width="100%"></video>

---

## 파이프라인

| 단계 | 방법 |
|------|------|
| 특징점 검출 | SIFT (Scale-Invariant Feature Transform) |
| 특징점 매칭 | FLANN + Lowe's ratio test (임계값 0.75) |
| 호모그래피 추정 | RANSAC (`cv2.findHomography`) |
| 워핑 | 공유 캔버스에 원근 변환 (`cv2.warpPerspective`) |
| 블렌딩 | 멀티 밴드(Laplacian pyramid) 블렌딩 |
| 후처리 | 내부 갭 인페인팅 + 자동 크롭 |

---

## 주요 기능

### 기본 파이프라인
SIFT로 특징점을 검출하고 FLANN + Lowe's ratio test로 정제한 대응점을 바탕으로 RANSAC 호모그래피를 추정, 공유 캔버스에 워핑합니다.

### 추가 기능 1 — 자동 참조 이미지 선택
항상 가운데 이미지를 기준으로 쓰는 대신, **인접 이미지 간 inlier 수가 가장 많은 이미지를 자동으로 기준점으로 선택**합니다. 누적 워핑 오차를 최소화하여 더 균형 잡힌 파노라마를 생성합니다.

### 추가 기능 2 — 자동 색상/노출 보정
워핑 전 LAB 색공간에서 **L·A·B 세 채널의 평균·표준편차를 기준 이미지에 맞게 이동**하여 밝기와 화이트밸런스 차이를 제거합니다. `--no-color-correct`로 비활성화할 수 있습니다.

```
out[c] = (src[c] - src_mean[c]) × (ref_std[c] / src_std[c]) + ref_mean[c]
```

### 추가 기능 3 — 멀티 밴드 블렌딩
단순 알파 블렌딩은 밝기 차이가 있을 때 이음새가 눈에 띕니다. **멀티 밴드(Laplacian 피라미드) 블렌딩**은 이미지를 주파수 대역별로 분해하여 각 대역을 거리 변환 기반 가중치 맵으로 독립적으로 블렌딩합니다.

```
weight[i] = distanceTransform(mask[i]) / Σ distanceTransform(mask[j])
result    = collapse(Σ LaplacianPyr[i] × GaussianPyr(weight[i]))
```

### 추가 기능 4 — 자동 크롭
워핑 후 캔버스에 생기는 검정 여백을 **경계선을 점진적으로 깎아 들어가는 방식**으로 가장 큰 유효 직사각형을 찾아 자동 제거합니다. `--no-crop`으로 비활성화할 수 있습니다.

### 추가 기능 5 — 원통형 투영
90° 이상의 넓은 파노라마에서 원근 호모그래피만으로는 가장자리 왜곡이 심해집니다. `--cylindrical` 옵션을 사용하면 각 이미지를 원통면에 투영한 후 정합하여 수직선을 유지하고 더 자연스러운 결과를 얻을 수 있습니다.

### 추가 기능 6 — 360° PTZ 뷰어
`ptz_viewer.py`는 파노라마 이미지를 **서버 없이 브라우저에서 바로 실행되는 HTML 파일** 하나로 패키징합니다.
- 파노라마를 **2:1 등장방형** 포맷으로 패딩 후 JPEG 인코딩하여 **base64**로 HTML에 내장
- **Three.js** `SphereGeometry(500)`으로 렌더링, 법선 벡터를 안쪽으로 뒤집어 구 내부에서 텍스처가 보이도록 처리
- **마우스/터치 드래그**로 시점 전환, **스크롤/핀치**로 FOV(화각) 조절 (10°–100°)
- **관성**: 포인터를 놓으면 속도가 매 프레임 0.89배로 감쇠

---

## 설치

```bash
pip install opencv-python numpy
```

> Python ≥ 3.8, OpenCV ≥ 4.4 (SIFT는 4.4부터 메인 패키지에 포함)

---

## 사용법

```bash
# 기본 파노라마 (왼쪽→오른쪽 순서)
python image_stitching.py 사진1.jpg 사진2.jpg 사진3.jpg

# 출력 파일명 지정
python image_stitching.py 사진1.jpg 사진2.jpg 사진3.jpg -o panorama.jpg

# 결과 창 표시 생략
python image_stitching.py 사진1.jpg 사진2.jpg 사진3.jpg --no-display

# 정합 후 360° PTZ 뷰어도 함께 생성
python image_stitching.py 사진1.jpg 사진2.jpg 사진3.jpg --ptz

# 블렌딩 모드 변경 (simple / linear / multiband)
python image_stitching.py 사진1.jpg 사진2.jpg 사진3.jpg --blend linear

# 원통형 투영 적용 (넓은 각도 촬영에 적합)
python image_stitching.py 사진1.jpg 사진2.jpg 사진3.jpg --cylindrical

# 후처리 옵션 비활성화
python image_stitching.py 사진1.jpg 사진2.jpg 사진3.jpg --no-color-correct
python image_stitching.py 사진1.jpg 사진2.jpg 사진3.jpg --no-crop
```

### 360° PTZ 뷰어 단독 생성

```bash
python ptz_viewer.py panorama.jpg              # → viewer.html
python ptz_viewer.py panorama.jpg -o tour.html
python ptz_viewer.py panorama.jpg --width 4096 --quality 90
```

생성된 `.html` 파일을 브라우저에서 열면 됩니다. 서버 불필요.

### 합성 이미지로 빠른 테스트

```bash
python generate_test_images.py     # test_images/ 폴더에 img_00~03.jpg 생성
python image_stitching.py test_images/img_00.jpg test_images/img_01.jpg test_images/img_02.jpg test_images/img_03.jpg -o result.jpg
```

---

## 동작 원리

### 1. 특징점 매칭
인접한 이미지 쌍마다 SIFT 키포인트를 검출합니다.  
FLANN 매칭 후 Lowe's ratio test로 신뢰도 높은 대응점만 남깁니다.

### 2. 자동 참조 이미지 선택
각 이미지의 인접 쌍 전체 inlier 수 합산을 연결성 점수로 사용합니다.  
점수가 가장 높은 이미지를 기준점으로 선택해 누적 워핑 오차를 최소화합니다.

### 3. 색상 보정
워핑 전, LAB 색공간에서 채널별 히스토그램을 기준 이미지에 맞게 이동합니다.

```
out[c] = (src[c] - src_mean[c]) × (ref_std[c] / src_std[c]) + ref_mean[c]
```

### 4. 호모그래피 체인 & 워핑
RANSAC으로 인접 쌍 간 호모그래피 H[i] (이미지 i → i+1)를 추정합니다.  
기준 이미지로부터 바깥 방향으로 누적 호모그래피를 체이닝합니다.

```
오른쪽: H_cumul[i+1] = H_cumul[i] @ inv(H[i])
왼쪽:   H_cumul[i]   = H_cumul[i+1] @ H[i]
```

### 5. 멀티 밴드 블렌딩

```
weight[i] = distanceTransform(mask[i]) / Σ distanceTransform(mask[j])

각 이미지에 대해:
    LaplacianPyr[i] × GaussianPyr(weight[i]) 를 블렌딩

result = 블렌딩된 피라미드 collapse
```

### 6. 갭 인페인팅 & 자동 크롭
워핑으로 생긴 내부 검정 갭을 `cv2.inpaint` (TELEA 방식)로 채웁니다.  
이후 경계선을 점진적으로 수축하여 유효 픽셀만 포함하는 가장 큰 직사각형으로 자동 크롭합니다.

---

## 파일 구조

```
WideFrame/
├── image_stitching.py      # 메인 정합 프로그램
├── ptz_viewer.py           # 360° PTZ 뷰어 생성기
├── generate_test_images.py # 합성 테스트 이미지 생성기
└── test_images/            # 테스트용 원본 이미지
    ├── 1.jpg
    ├── 2.jpg
    └── 3.jpg
```
