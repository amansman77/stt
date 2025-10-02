#!/usr/bin/env python3
"""
STT 실험 실행 스크립트
설정에 따라 전사 실행하고 결과를 표준 폴더에 저장
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

def create_experiment_dir() -> str:
    """실험 디렉토리 생성"""
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    exp_dir = f"experiments/exp-{timestamp}"
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir

def save_config(exp_dir: str, args: argparse.Namespace):
    """설정을 config.json으로 저장"""
    config = {
        'model': args.model,
        'beam_size': args.beam_size,
        'temperatures': args.temperatures,
        'vad': args.vad,
        'prompt': args.prompt,
        'preprocess': args.preprocess,
        'files': args.files,
        'timestamp': datetime.now().isoformat(),
        'script_version': '1.0'
    }
    
    config_path = os.path.join(exp_dir, 'config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"설정 저장: {config_path}")

def run_transcription(exp_dir: str, args: argparse.Namespace):
    """전사 실행"""
    print("전사 실행 중...")
    
    # ultra_precision_stt.py를 수정하여 실험 설정 적용
    script_content = f'''#!/usr/bin/env python3
"""
실험용 STT 스크립트 - {exp_dir}
"""

import os
import pandas as pd
import tempfile
import subprocess
import warnings
from faster_whisper import WhisperModel
warnings.filterwarnings("ignore")

class ExperimentSTT:
    def __init__(self):
        self.audio_dir = "/Users/hosung/Documents/05_글나무/한국어 샘플 오디오"
        self.output_file = "{exp_dir}/results.csv"
        
        # 실험 설정
        model_size = "{args.model}"
        print(f"Whisper {{model_size}} 모델 로딩 중...")
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        
        # 디코딩 설정
        self.beam_size = {args.beam_size}
        self.temperatures = {args.temperatures}
        vad_dict = {{"on": True, "off": False}}
        self.vad_filter = vad_dict["{args.vad}"]
        self.condition_on_previous_text = False
        
        # 프롬프트 설정
        if "{args.prompt}" == "on":
            self.domain_prompt = "UI 조작 용어: 테두리, 딜리트, 삭제, 드래그, 드롭, 더블클릭, 우클릭, 좌클릭, 아이콘, 쓰레기통, 복사, 붙여넣기, 선택, 이동, 크기조절, 최소화, 최대화, 닫기, 저장, 열기, 새로고침, 뒤로가기, 앞으로가기, 홈, 설정, 메뉴, 도구, 편집, 보기, 파일, 폴더, 창, 화면, 모니터, 키보드, 마우스, 터치, 스크롤, 확대, 축소, 회전, 뒤집기, 자르기, 붙이기, 되돌리기, 다시실행"
        else:
            self.domain_prompt = ""
        
        # 전처리 설정
        self.preprocess = "{args.preprocess}"
    
    def preprocess_audio(self, file_path):
        """오디오 전처리"""
        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = temp_file.name
            
            if self.preprocess == "hp_lp":
                cmd = [
                    'ffmpeg', '-i', file_path,
                    '-acodec', 'pcm_s16le',
                    '-ac', '1',
                    '-ar', '16000',
                    '-af', 'highpass=f=80,lowpass=f=8000',
                    '-f', 'wav',
                    '-y',
                    temp_path
                ]
            else:  # none
                cmd = [
                    'ffmpeg', '-i', file_path,
                    '-acodec', 'pcm_s16le',
                    '-ac', '1',
                    '-ar', '16000',
                    '-f', 'wav',
                    '-y',
                    temp_path
                ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"전처리 실패: {{result.stderr}}")
                return None
            
            return temp_path
            
        except Exception as e:
            print(f"전처리 오류: {{e}}")
            return None
    
    def transcribe_audio(self, audio_path):
        """Whisper 전사"""
        try:
            segments, info = self.model.transcribe(
                audio_path,
                language="ko",
                vad_filter=self.vad_filter,
                beam_size=self.beam_size,
                best_of=5,
                temperature=self.temperatures,
                condition_on_previous_text=self.condition_on_previous_text,
                initial_prompt=self.domain_prompt,
                word_timestamps=True
            )
            
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())
            
            full_text = " ".join(text_parts).strip()
            return full_text, info.language_probability
            
        except Exception as e:
            print(f"전사 실패: {{e}}")
            return "", 0.0
    
    def run(self):
        """실험 실행"""
        # 파일 목록 결정
        if "{args.files}" == "all":
            audio_files = [f for f in os.listdir(self.audio_dir) if f.endswith('.wav')]
        else:
            audio_files = [f.strip() for f in "{args.files}".split(',')]
        
        audio_files.sort()
        print(f"처리할 파일 수: {{len(audio_files)}}")
        
        results = []
        for filename in audio_files:
            print(f"처리 중: {{filename}}")
            file_path = os.path.join(self.audio_dir, filename)
            
            if not os.path.exists(file_path):
                print(f"파일 없음: {{file_path}}")
                continue
            
            # 전처리
            processed_path = self.preprocess_audio(file_path)
            if not processed_path:
                results.append({{
                    '파일명': filename,
                    '전사결과': '',
                    '처리일시': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
                }})
                continue
            
            try:
                # 전사
                text, confidence = self.transcribe_audio(processed_path)
                results.append({{
                    '파일명': filename,
                    '전사결과': text,
                    '처리일시': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
                }})
                print(f"  결과: '{{text[:50]}}...'")
                
            finally:
                # 임시 파일 정리
                if processed_path and os.path.exists(processed_path):
                    os.unlink(processed_path)
        
        # 검수 데이터 포함하여 결과 저장
        # 원본 CSV에서 검수 데이터 가져오기
        try:
            original_df = pd.read_csv("/Users/hosung/Documents/05_글나무/초고정밀_STT_결과.csv")
            reference_dict = dict(zip(original_df['파일명'], original_df['검수']))
        except:
            reference_dict = {{}}
        
        # 결과에 검수 데이터 추가
        for result in results:
            filename = result['파일명']
            if filename in reference_dict:
                result['검수'] = reference_dict[filename]
            else:
                result['검수'] = ''
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_file, index=False, encoding='utf-8-sig')
        print(f"결과 저장: {{self.output_file}}")

if __name__ == "__main__":
    stt = ExperimentSTT()
    stt.run()
'''
    
    # 임시 스크립트 파일 생성
    temp_script = os.path.join(exp_dir, 'temp_experiment.py')
    with open(temp_script, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    try:
        # 스크립트 실행
        result = subprocess.run([
            sys.executable, temp_script
        ], capture_output=True, text=True, cwd="/Users/hosung/Documents/05_글나무")
        
        if result.returncode != 0:
            print(f"전사 실행 실패: {result.stderr}")
            return False
        
        print("전사 실행 완료")
        print(result.stdout)
        return True
        
    finally:
        # 임시 스크립트 삭제
        if os.path.exists(temp_script):
            os.unlink(temp_script)

def run_scoring(exp_dir: str, args: argparse.Namespace):
    """채점 실행"""
    if not args.score:
        return
    
    print("채점 실행 중...")
    
    results_file = os.path.join(exp_dir, 'results.csv')
    scored_file = os.path.join(exp_dir, 'scored.csv')
    
    if not os.path.exists(results_file):
        print("결과 파일이 없습니다.")
        return
    
    # score_results.py 실행
    cmd = [
        sys.executable, 'score_results.py',
        '--input', results_file,
        '--output', scored_file,
        '--use-tagging', 'false'
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, cwd="/Users/hosung/Documents/05_글나무")
        
        if result.returncode != 0:
            print(f"채점 실행 실패: {result.stderr}")
            return False
        
        print("채점 실행 완료")
        print(result.stdout)
        return True
        
    except Exception as e:
        print(f"채점 오류: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description='STT 실험 실행')
    parser.add_argument('--model', choices=['medium', 'large-v3'], default='medium', help='Whisper 모델')
    parser.add_argument('--beam-size', type=int, default=10, help='빔 크기')
    parser.add_argument('--temperatures', nargs='+', type=float, default=[0.0, 0.2], help='온도 값들')
    parser.add_argument('--vad', choices=['on', 'off'], default='on', help='VAD 필터')
    parser.add_argument('--prompt', choices=['on', 'off'], default='on', help='도메인 프롬프트')
    parser.add_argument('--preprocess', choices=['none', 'hp_lp'], default='hp_lp', help='전처리 방식')
    parser.add_argument('--files', default='all', help='처리할 파일 (all 또는 쉼표구분)')
    parser.add_argument('--score', action='store_true', help='실행 후 채점')
    
    args = parser.parse_args()
    
    print("=== STT 실험 실행 ===")
    print(f"모델: {args.model}")
    print(f"빔 크기: {args.beam_size}")
    print(f"온도: {args.temperatures}")
    print(f"VAD: {args.vad}")
    print(f"프롬프트: {args.prompt}")
    print(f"전처리: {args.preprocess}")
    print(f"파일: {args.files}")
    print(f"채점: {args.score}")
    
    # 실험 디렉토리 생성
    exp_dir = create_experiment_dir()
    print(f"실험 디렉토리: {exp_dir}")
    
    # 설정 저장
    save_config(exp_dir, args)
    
    # 전사 실행
    if not run_transcription(exp_dir, args):
        print("전사 실행 실패")
        sys.exit(1)
    
    # 채점 실행
    if args.score:
        if not run_scoring(exp_dir, args):
            print("채점 실행 실패")
            sys.exit(1)
    
    print(f"실험 완료: {exp_dir}")

if __name__ == "__main__":
    main()