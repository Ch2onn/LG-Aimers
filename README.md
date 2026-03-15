# LG AI Hackathon: EXAONE W8A8 Quantization (SOTA)

<p align="center">
  <img src="assets/LGAimers.jpg" alt="LG Aimers leaderboard screenshot" width="900" />
</p>

이 레포지토리는 본 팀의 최고 점수를 달성한 **(W8A8)** 모델의 재현(Reproducibility)을 위한 코드와 데이터입니다.

## 🚀 핵심 전략 (Key Strategy)
기존 W4A16 (AWQ, GPTQ) 기반의 양자화 방식들이 가진 '지식 손실'의 한계를 돌파하기 위해, 모델의 가중치와 활성화 함수를 모두 8비트로 압축하는 **W8A8 (Weights 8-bit, Activations 8-bit)** 알고리즘인 `QuantizationModifier`를 도입했습니다.

여기에 과거 여러 실험에서 찾아낸 **황금 데이터 비율 (위키백과 95% + 일반 뉴스 5%)** 을 캘리브레이션 텍스트로 주입하여, W8A8 압축 과정에서 발생하는 정보 왜곡을 완벽하게 동기화시키는 데 성공했습니다. 

결과적으로, 타임아웃 페널티를 여유롭게 피하는 9분 10초대의 런타임과, 역대 최고 정답률인 0.6326점(PerfNorm)을 동시에 달성하였습니다.

## 📁 폴더 구조 (Directory Structure)
- `scripts/`: 모델을 W8A8로 깎는 파이썬 엔진 메인 코드(`quantize_w8a8_modifier.py`)와 95:5 황금 비율의 캘리브레이션 텍스트를 추출했던 데이터 전처리 파이썬 스크립트(`build_elite_calib_from_labeled_seeds.py`) 원본 코드.
- `data/`: `scripts/` 내부의 데이터 전처리 코드를 통해 실제로 생성 완료된 **1024 샘플 규모의 최적화된 혼합 캘리브레이션 데이터셋** 원본.
- `run_quantization.sh`: 평가 환경 서버에서 원클릭으로 압축부터 패키징(`submit.zip`)까지 수행하는 통합 셸 실행 스크립트.

## ⚙️ 재현 방법 (How to Reproduce)
**1. 필수 파이썬 의존성 설치**
우선 `llmcompressor`와 호환성을 맞춘 라이브러리 목록을 설치합니다.
```bash
pip install -r requirements.txt
```

**2. 모델 양자화 및 제출 팩(.zip) 생성**
사전 학습된 `EXAONE-4.0-1.2B` 원본 모델의 위치를 인자로 전달하여 셸 파일의 스크립트를 실행합니다. 
경로를 명시하지 않으면 디폴트값으로 현재 디렉토리(`./EXAONE-4.0-1.2B`)에서 가중치를 스캔하여 가져옵니다.
```bash
bash run_quantization.sh <원본 모델 파일 절대 경로>
```

**3. 결과 파일 생성 확인**
실행 과정(압축 + 메타데이터 추출 + 허깅페이스 토크나이저 복제)이 완전히 종료되면, 콘솔에 `[W8A8 QUANTIZATION AND PACKAGING DONE]` 이(가) 송출되며 동일한 폴더 안에 제출용 최종 파일인 **`submit.zip`** 이 생성됩니다.
