# mac-stt

Apple Silicon에서 API 서버 없이 직접 실행하는 독립 STT CLI입니다.

초기 버전은 AgoraAI parsing-server의 오디오 경로에서 다음 부분만 분리합니다.

```text
audio/video file
  -> FunASR FSMN-VAD (CPU)
  -> Qwen3-ASR (Transformers, MPS)
  -> Qwen3 Forced Aligner (선택)
  -> FunASR CAM++ speaker diarization (CPU)
  -> JSON / Markdown / SRT / VTT
```

FastAPI, parsing proxy, PostgreSQL, Qdrant, Neo4j 및 vLLM 서버는 사용하지 않습니다.

## 요구 사항

- Apple Silicon Mac
- macOS와 Metal 지원 GPU
- Python 3.11~3.13
- 모델 최초 다운로드를 위한 인터넷 연결
- `ffmpeg`/`ffprobe`

M4A, MP4, MOV, WebM처럼 `libsndfile`이 직접 열지 못하는 입력은 실행 중 임시 16kHz mono
WAV로 변환하며 원본 파일은 변경하지 않습니다.

Mac Studio 초기 설정:

```bash
brew install python@3.13 ffmpeg
./scripts/bootstrap.sh
source .venv/bin/activate
mac-stt doctor
```

## 사용법

빠른 검증에는 0.6B 모델을 권장합니다.

```bash
mac-stt transcribe ./sample.m4a \
  --model Qwen/Qwen3-ASR-0.6B \
  --language Korean \
  --format json \
  --output ./sample.json
```

타임스탬프 포함:

```bash
mac-stt transcribe ./sample.m4a \
  --model Qwen/Qwen3-ASR-1.7B \
  --language Korean \
  --timestamps \
  --format srt \
  --output ./sample.srt
```

화자 분리 포함:

```bash
mac-stt transcribe ./meeting.m4a \
  --model Qwen/Qwen3-ASR-1.7B \
  --language Korean \
  --diarization \
  --num-speakers 2 \
  --format json \
  --output ./meeting.json
```

VAD는 기본 활성화되며 `--no-vad`로 끌 수 있습니다. 화자 분리는 `--diarization`을 지정할
때만 CAM++ 모델을 로드하고, 타임스탬프도 자동으로 활성화합니다.

VAD 발화 구간은 긴 무음에서 분리하고 기본 45초, 최대 75초 단위로 병합합니다. 연결된
청크에는 1초 overlap을 적용하며 forced alignment 결과를 기준으로 중복 구간을 제거합니다.
CLI의 `--target-chunk-ms`, `--max-chunk-ms`, `--max-gap-ms`,
`--chunk-overlap-ms` 또는 대응 환경 변수로 조정할 수 있습니다.

회의 참석자 수를 알면 `--num-speakers`를 지정하는 것이 좋습니다. 자동 화자 수 추정이
필요하면 생략하고, `--speaker-threshold`로 CAM++ 병합 임계값을 조정할 수 있습니다.

## 품질 평가

사람이 교정한 정답 JSON과 생성 결과 JSON이 있으면 CER, speaker-attributed CER, DER를
계산할 수 있습니다. 한국어 CER 계산에서는 공백과 문장부호를 제외합니다.
DER는 기본 100ms 단일 화자 프레임 기준이며 overlap speech와 collar는 적용하지 않습니다.
평가 시 최상위 `text`는 사용하지 않고 시간순 `segments[].text`를 자동으로 합쳐 사용하므로,
교정본에서는 segment의 텍스트와 화자, 필요한 시간 경계만 수정하면 됩니다.

```bash
mac-stt evaluate ./reference.json ./meeting.json --output ./metrics.json
```

화자 임계값 비교 예시:

```bash
for threshold in 0.68 0.73 0.78 0.83 0.88; do
  mac-stt transcribe ./meeting.m4a \
    --model Qwen/Qwen3-ASR-1.7B \
    --language Korean \
    --diarization \
    --num-speakers 2 \
    --speaker-threshold "$threshold" \
    --output "./meeting-$threshold.json"
done
```

`--device auto`는 MPS를 우선하고 사용할 수 없으면 CPU로 폴백합니다. MPS에서 지원하지
않는 PyTorch 연산은 기본적으로 CPU fallback을 허용합니다.

## 현재 범위

- FunASR FSMN-VAD 기반 발화 감지와 장시간 오디오 청킹
- Qwen3-ASR 직접 추론
- Qwen3 Forced Aligner 기반 단어 타임스탬프
- CAM++ 화자 임베딩과 자동 화자 클러스터링
- JSON, Markdown, SRT, VTT 출력
- MPS/CPU 자동 선택

ASR과 forced aligner는 MPS, VAD와 화자 분리는 CPU에서 실행합니다.
