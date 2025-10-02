# 한국어 STT 전사 프로젝트

## 프로젝트 개요

한국어 음성 전사(Speech-to-Text) 정확도 향상을 위한 실험 및 자동화 시스템입니다. Whisper 모델을 기반으로 다양한 설정을 실험하여 최적의 전사 성능을 달성합니다.

## 주요 목표

- **STT 정확도 향상**: 한국어 음성 전사의 정확도 극대화
- **자동화 시스템**: 실험 설정 변경 및 결과 평가 자동화
- **체계적 실험**: 다양한 모델/설정 조합의 객관적 비교
- **품질 관리**: 자동 채점 시스템을 통한 품질 지표 관리

## 프로젝트 구조

```
05_글나무/
├── README.md                           # 프로젝트 개요
├── requirements.txt                    # Python 의존성
├── 가이드라인.md                       # 전사 규칙 및 가이드라인
├── STT_모델_실험_기록.md              # 모델 실험 기록
├── ultra_precision_stt.py             # 최종 STT 스크립트
├── score_results.py                   # 자동 채점 스크립트
├── run_experiment.py                  # 실험 실행 스크립트
├── 초고정밀_STT_결과.csv              # 기준선 전사 결과
├── 초고정밀_STT_결과_scored.csv       # 채점된 기준선 결과
├── 국어 발화 전사 샘플테스트_251002.xlsx  # 원본 엑셀 파일
├── 한국어 샘플 오디오/                # 오디오 파일들 (20개)
├── experiments/                       # 실험 결과 저장소
│   ├── exp-20251003-002219/          # 최소 설정 실험
│   ├── exp-20251003-002438/          # Large-v3 실험
│   ├── experiment_summary.md         # 실험 요약 보고서
│   └── summary.csv                    # 실험 요약 데이터
└── venv/                             # Python 가상환경
```

## 핵심 기능

### 1. STT 전사 시스템
- **Whisper 모델**: medium/large-v3 지원
- **고급 전처리**: ffmpeg 기반 오디오 최적화
- **도메인 프롬프트**: UI 용어 사전 활용
- **VAD 필터링**: 무음 구간 자동 제거

### 2. 자동 채점 시스템
- **CER 계산**: 문자 오류율 측정
- **토큰 유사도**: SequenceMatcher 기반 유사도
- **품질 점수**: 종합적인 품질 평가
- **자동 판정**: Accept/Review/Reject 분류

### 3. 실험 관리 시스템
- **설정 스냅샷**: 실험 설정 자동 저장
- **결과 추적**: 실험별 성능 지표 관리
- **비교 분석**: 설정별 성능 비교
- **자동화**: CLI 기반 실험 실행

## 성능 지표

### 기준선 성능 (최적 설정)
- **평균 CER**: 0.251
- **평균 품질점수**: 0.749
- **Accept 비율**: 55.0%
- **Review 비율**: 25.0%
- **Reject 비율**: 20.0%

### 최적 설정
- **모델**: Whisper medium
- **빔 크기**: 10
- **온도**: [0.0, 0.2]
- **VAD**: 활성화
- **프롬프트**: UI 용어 사전 활성화
- **전처리**: highpass=80, lowpass=8000

## 사용 방법

### 환경 설정
```bash
# 가상환경 활성화
source venv/bin/activate

# 의존성 설치
pip install -r requirements.txt
```

### 기본 사용법

#### 1. STT 전사 실행
```bash
python3 ultra_precision_stt.py
```

#### 2. 자동 채점
```bash
python3 score_results.py --input 초고정밀_STT_결과.csv --output 초고정밀_STT_결과_scored.csv --use-tagging false
```

#### 3. 실험 실행
```bash
# 기본 실험
python3 run_experiment.py --model medium --beam-size 10 --temperatures 0.0 0.2 --vad on --prompt on --preprocess hp_lp --files all --score

# 최소 설정 실험
python3 run_experiment.py --model medium --beam-size 5 --temperatures 0.0 --vad off --prompt off --preprocess none --files all --score

# Large-v3 실험
python3 run_experiment.py --model large-v3 --beam-size 8 --temperatures 0.0 0.2 --vad on --prompt on --preprocess hp_lp --files all --score
```

## 실험 결과

### 설정별 성능 비교

| 설정 | 평균 CER | 품질점수 | Accept | Review | Reject | 등급 |
|------|----------|----------|--------|--------|--------|------|
| **기준선** | **0.251** | **0.749** | **55.0%** | **25.0%** | **20.0%** | **🥇** |
| 최소 설정 | 1.922 | 0.601 | 25.0% | 35.0% | 40.0% | 🥉 |
| Large-v3 | 1.143 | 0.648 | 35.0% | 35.0% | 30.0% | 🥈 |

### 핵심 발견사항
1. **기준선이 최적**: 현재 설정이 모든 지표에서 최고 성능
2. **VAD 중요**: VAD 비활성화 시 성능 대폭 저하
3. **프롬프트 효과**: UI 용어 사전이 정확도 향상에 기여
4. **전처리 필요**: 오디오 전처리가 품질 향상에 필수

## 기술 스택

- **Python 3.12**: 메인 개발 언어
- **faster-whisper**: Whisper 모델 구현
- **pandas**: 데이터 처리 및 분석
- **ffmpeg**: 오디오 전처리
- **pydub**: 오디오 파일 처리
- **openpyxl**: 엑셀 파일 처리

## 주요 파일 설명

### 스크립트 파일
- `ultra_precision_stt.py`: 최종 STT 전사 스크립트
- `score_results.py`: 자동 채점 시스템
- `run_experiment.py`: 실험 실행 시스템

### 데이터 파일
- `초고정밀_STT_결과.csv`: 기준선 전사 결과
- `초고정밀_STT_결과_scored.csv`: 채점된 결과
- `국어 발화 전사 샘플테스트_251002.xlsx`: 원본 엑셀 파일

### 문서 파일
- `가이드라인.md`: 전사 규칙 및 가이드라인
- `STT_모델_실험_기록.md`: 모델 실험 기록
- `experiments/experiment_summary.md`: 실험 요약 보고서

## 향후 계획

### 단기 계획
1. **문제 파일 개별 처리**: 웃음소리 파일 등 특수 케이스 처리
2. **도메인별 모델**: UI 용어 vs 일반 대화 분리
3. **품질 점수 기반 필터링**: 자동 품질 관리 시스템

### 장기 계획
1. **앙상블 모델**: 여러 모델 결과 조합
2. **실시간 처리**: 스트리밍 오디오 처리
3. **다국어 지원**: 영어, 일본어 등 확장

## 문의 및 지원

프로젝트 관련 문의사항이나 개선 제안이 있으시면 언제든지 연락주세요.

---

**프로젝트 완성일**: 2025-10-03  
**최종 성능**: 평균 CER 0.251, Accept 비율 55.0%  
**상태**: 완료
