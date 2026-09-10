# Mac Studio Validation

검증일: 2026-09-08

## 환경

- Apple M2 Max, 30-core GPU
- Unified memory 64GB
- macOS 26.6.2
- Python 3.13.15
- PyTorch 2.11.0
- torchaudio 2.11.0
- MPS built/available: true/true
- qwen-asr 0.0.6
- FunASR 1.3.26

## 결과

macOS `say`로 만든 3.456초 한국어 샘플을 사용했습니다.

| Model | Forced alignment | Result |
|---|---:|---|
| Qwen3-ASR-0.6B | no | 성공 |
| Qwen3-ASR-0.6B | yes | 성공, 한국어 word timestamp 생성 |
| Qwen3-ASR-1.7B | yes | 성공, 한국어 word timestamp 생성 |

캐시된 Qwen3-ASR-1.7B와 forced aligner를 새 프로세스에서 실행한 측정값:

- 총 실행 시간: 16.79초
- maximum resident set size: 약 5.6GB
- peak memory footprint: 약 8.3GB
- swap: 0

최초 실행은 모델 다운로드를 포함해 약 98.84초가 걸렸습니다.

## FunASR VAD / CAM++ 검증

3.456초 한국어 합성 음성에서 VAD, Qwen3-ASR 0.6B, forced aligner, CAM++ 전체 경로가
성공했습니다. 하나의 화자 `SPK_0`와 0~3.44초 발화 구간이 생성됐습니다.

`torch`와 `torchaudio`는 바이너리 호환성을 위해 2.11.0으로 함께 고정했습니다. 이 조합에서
MPS가 정상 활성화되고 Qwen 추론도 통과했습니다.

## 실제 15분 M4A 회의

입력은 AAC mono 16kHz, 916.404초, 7.1MB 파일입니다. M4A는 `libsndfile`이 직접 열지
못하므로 CLI가 임시 16kHz mono WAV로 변환한 뒤 모델에 전달했습니다.

| 항목 | Qwen3-ASR 0.6B | Qwen3-ASR 1.7B |
|---|---:|---:|
| 처리 시간 | 139.30초 | 112.74초 |
| 텍스트 길이 | 6,439자 | 5,120자 |
| 정렬 segment | 2,477 | 1,803 |
| 원본 끝까지 미커버 | 96.479초 | 11.999초 |
| 최다 반복 10-gram | 38회 | 1회 |
| peak memory footprint | 약 9.87GB | 약 13.05GB |
| swap | 0 | 0 |

0.6B는 중간 구간에서 동일 문장이 반복되는 degeneration이 발생했습니다. 1.7B에서는
반복이 관찰되지 않았고 타임라인도 원본을 거의 끝까지 커버해 이 데이터에는 1.7B를 기본
모델로 사용하는 것이 적합합니다.

## 실제 15분 M4A + VAD + 화자 분리

기존 검증 설정은 180초 VAD 청크, Qwen3-ASR 1.7B, forced aligner, CAM++ CPU 화자
분리입니다.

- VAD 발화 구간: 236개
- 검출된 총 발화: 771.9초
- 마지막 VAD 발화 종료: 820.280초
- 자동 화자 수: 2명 (`SPK_0`, `SPK_1`)
- 그룹화된 발화 구간: 56개
- 0ms 길이 구간: 0개
- 텍스트 길이: 5,091자
- 최다 반복 10-gram: 1회
- 총 실행 시간: 331.56초, 실시간 대비 약 0.36배
- maximum resident set size: 약 5.58GB
- peak memory footprint: 약 19.40GB
- swap: 0

원본의 마지막 약 96초는 VAD가 발화로 판정하지 않은 무음/비발화 구간입니다. 무-VAD 전사에서
904초에 생성된 짧은 토큰은 이 구간의 발화 근거로 사용하지 않았습니다.

### 개선 설정 재측정

기본 청킹을 45초 목표, 75초 상한, 1.2초 최대 무음 간격, 1초 overlap으로 변경하고
화자 수를 2명으로 지정했습니다.

- 생성된 ASR 청크: 23개
- 자동 화자 수: 2명 (`SPK_0`, `SPK_1`)
- 그룹화된 발화 구간: 46개
- 마지막 정렬 발화 종료: 819.720초
- 0ms 길이 구간: 0개
- 텍스트 길이: 5,299자
- 최다 반복 10-gram: 1회
- 총 실행 시간: 256.00초, 기존 331.56초 대비 약 22.8% 감소
- maximum resident set size: 약 5.58GB
- peak memory footprint: 약 18.92GB
- swap: 0

정답 전사와 RTTM 수준의 화자 정답이 없으므로 CER와 DER의 절대 개선 여부는 아직 판정할 수
없습니다. `mac-stt evaluate` 명령을 추가했으며, 동일 JSON 구조의 수동 교정본을 기준으로
CER, speaker-attributed CER, DER를 계산할 수 있습니다.

## 확인된 제한

- CAM++ 화자 ID는 실제 인물 이름이 아닌 상대 라벨입니다.
- 겹침 발화는 단일 화자 라벨로 귀속됩니다.
- `qwen-asr` 내부에서 무시되는 `temperature` generation flag 경고가 출력되지만 추론은
  정상 완료됩니다.
