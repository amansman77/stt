#!/usr/bin/env python3
"""
초고정밀 STT 스크립트
large-v3 모델 + 고급 전처리 + 디코딩 튜닝 + 품질 점수
"""

import os
import pandas as pd
import tempfile
import subprocess
import warnings
import numpy as np
from faster_whisper import WhisperModel
warnings.filterwarnings("ignore")

class UltraPrecisionSTT:
    def __init__(self):
        self.audio_dir = "/Users/hosung/Documents/05_글나무/한국어 샘플 오디오"
        self.excel_path = "/Users/hosung/Documents/05_글나무/국어 발화 전사 샘플테스트_251002.xlsx"
        
        # Whisper medium 모델 초기화 (large-v3는 일부 파일에서 과도한 복잡성 문제)
        print("Whisper medium 모델 로딩 중...")
        self.model = WhisperModel("medium", device="cpu", compute_type="int8")
        
        # 태깅 기준
        self.tagging_rules = {
            'skip': 'Skip',
            'no_speech': 'No_speech', 
            'no_speech_music': 'No_speech&Music',
            'music': 'Music',
            'normal': ''  # 일반 음성 발화
        }
        
        # 확장된 UI 도메인 프롬프트
        self.domain_prompt = "UI 조작 용어: 테두리, 딜리트, 삭제, 드래그, 드롭, 더블클릭, 우클릭, 좌클릭, 아이콘, 쓰레기통, 복사, 붙여넣기, 선택, 이동, 크기조절, 최소화, 최대화, 닫기, 저장, 열기, 새로고침, 뒤로가기, 앞으로가기, 홈, 설정, 메뉴, 도구, 편집, 보기, 파일, 폴더, 창, 화면, 모니터, 키보드, 마우스, 터치, 스크롤, 확대, 축소, 회전, 뒤집기, 자르기, 붙이기, 되돌리기, 다시실행"
    
    def ultra_preprocess_audio(self, file_path):
        """초고급 오디오 전처리"""
        try:
            print(f"    초고급 전처리 시작: {file_path}")
            
            # 임시 파일 생성
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = temp_file.name
            
            # ffmpeg로 초고급 전처리
            cmd = [
                'ffmpeg', '-i', file_path,
                '-acodec', 'pcm_s16le',  # 16비트 PCM
                '-ac', '1',  # 모노
                '-ar', '16000',  # 16kHz
                '-af', 'highpass=f=80,lowpass=f=8000',  # 보수적 필터
                '-f', 'wav',
                '-y',  # 덮어쓰기
                temp_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"    전처리 실패: {result.stderr}")
                return None
            
            print(f"    초고급 전처리 완료: {temp_path}")
            return temp_path
            
        except Exception as e:
            print(f"    전처리 오류: {e}")
            return None
    
    def transcribe_ultra_precision(self, audio_path):
        """초고정밀 Whisper 전사"""
        try:
            print(f"    초고정밀 Whisper 전사 시작...")
            
            # 초고정밀 Whisper 전사 실행
            segments, info = self.model.transcribe(
                audio_path,
                language="ko",  # 한국어 지정
                vad_filter=True,  # VAD 활성화
                beam_size=10,  # 빔 크기 증가
                best_of=5,  # 후보 수
                patience=1.0,  # 인내심
                temperature=[0.0, 0.2],  # 온도 스케줄링 (더 보수적)
                condition_on_previous_text=False,  # 이전 텍스트 의존성 제거
                initial_prompt=self.domain_prompt,  # 확장된 도메인 프롬프트
                word_timestamps=True,  # 단어 타임스탬프
                no_speech_threshold=0.1,  # 무음 임계값
                log_prob_threshold=-1.0,  # 로그 확률 임계값
                compression_ratio_threshold=2.4,  # 압축 비율 임계값
            )
            
            # 세그먼트들을 하나의 텍스트로 결합
            text_parts = []
            total_log_prob = 0
            segment_count = 0
            
            for segment in segments:
                text_parts.append(segment.text.strip())
                if hasattr(segment, 'avg_log_prob'):
                    total_log_prob += segment.avg_log_prob
                segment_count += 1
            
            full_text = " ".join(text_parts).strip()
            avg_log_prob = total_log_prob / segment_count if segment_count > 0 else 0
            
            # 품질 점수 계산
            quality_score = self.calculate_quality_score(full_text, avg_log_prob, info)
            
            print(f"    초고정밀 결과: '{full_text}'")
            print(f"    언어 감지: {info.language} (확신도: {info.language_probability:.2f})")
            print(f"    평균 로그확률: {avg_log_prob:.2f}")
            print(f"    품질 점수: {quality_score:.2f}")
            
            return full_text, info.language_probability, quality_score
            
        except Exception as e:
            print(f"    초고정밀 전사 실패: {e}")
            return None, 0.0, 0.0
    
    def calculate_quality_score(self, text, avg_log_prob, info):
        """품질 점수 계산"""
        try:
            # 기본 점수 (로그확률 기반)
            log_prob_score = max(0, min(1, (avg_log_prob + 2) / 2))  # -2~0 → 0~1
            
            # 길이 점수 (너무 짧거나 길면 감점)
            length_score = 1.0
            if len(text) < 5:
                length_score = 0.3
            elif len(text) > 200:
                length_score = 0.8
            
            # 언어 확신도 점수
            language_score = info.language_probability
            
            # 종합 점수 (가중 평균)
            quality_score = (log_prob_score * 0.4 + length_score * 0.3 + language_score * 0.3)
            
            return quality_score
            
        except Exception as e:
            print(f"    품질 점수 계산 오류: {e}")
            return 0.5
    
    def analyze_audio_content_ultra(self, text, confidence, quality_score):
        """초고정밀 전사 결과 분석"""
        try:
            if not text or len(text.strip()) < 2:
                return 'no_speech', ""
            
            # 품질 점수가 너무 낮으면 리뷰 필요
            if quality_score < 0.6:
                print(f"    ⚠️  리뷰 필요: 품질 점수 {quality_score:.2f}")
                return 'normal', text + " [리뷰 필요]"
            
            # 음악 키워드 체크
            music_keywords = ['음악', '노래', '멜로디', '리듬', 'music', 'song', 'sing']
            if any(keyword in text.lower() for keyword in music_keywords):
                return 'music', text
            
            # 노이즈/잡음 체크
            noise_keywords = ['음', '소리', '노이즈', '비프', '삐', '삑', 'beep', 'noise', 'sound']
            if any(keyword in text.lower() for keyword in noise_keywords) and len(text) < 5:
                return 'no_speech', text
            
            # 확신도가 너무 낮으면 Skip
            if confidence < 0.3:
                return 'skip', text
            
            # 일반 음성으로 판단
            return 'normal', text
            
        except Exception as e:
            print(f"    분석 오류: {e}")
            return 'skip', ""
    
    def process_audio_file_ultra(self, filename):
        """초고정밀 개별 오디오 파일 처리"""
        file_path = os.path.join(self.audio_dir, filename)
        
        if not os.path.exists(file_path):
            print(f"파일 없음: {file_path}")
            return None, None, None
        
        print(f"초고정밀 처리 중: {filename}")
        
        # 초고급 오디오 전처리
        processed_path = self.ultra_preprocess_audio(file_path)
        if processed_path is None:
            return 'skip', "", 0.0
        
        try:
            # 초고정밀 Whisper 전사
            text, confidence, quality_score = self.transcribe_ultra_precision(processed_path)
            
            if text is None:
                return 'skip', "", 0.0
            
            # 초고정밀 내용 분석
            tag, transcription = self.analyze_audio_content_ultra(text, confidence, quality_score)
            
            print(f"  최종 태깅: {tag}, 전사: {transcription[:50]}...")
            print(f"  품질 점수: {quality_score:.2f}")
            
            return tag, transcription, quality_score
            
        finally:
            # 임시 파일 정리
            if processed_path and os.path.exists(processed_path):
                os.unlink(processed_path)
    
    def save_results_csv(self, results):
        """초고정밀 결과를 CSV 파일로 저장"""
        try:
            # 결과 데이터프레임 생성
            data = []
            for filename, (tag, transcription, quality_score) in results.items():
                data.append({
                    '파일명': filename,
                    '태깅': self.tagging_rules.get(tag, tag),
                    '전사결과': transcription,
                    '품질점수': f"{quality_score:.2f}",
                    '처리일시': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
                })
            
            df = pd.DataFrame(data)
            
            # CSV 파일로 저장
            csv_path = "/Users/hosung/Documents/05_글나무/초고정밀_STT_결과.csv"
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            
            print(f"초고정밀 결과 CSV 저장 완료: {csv_path}")
            print(f"처리된 파일 수: {len(data)}")
            
            # 결과 요약 출력
            print("\n=== 초고정밀 결과 요약 ===")
            for _, row in df.iterrows():
                print(f"{row['파일명']}: {row['전사결과'][:30]}... (품질: {row['품질점수']})")
            
        except Exception as e:
            print(f"CSV 저장 오류: {e}")
    
    def process_batch_ultra(self, file_list):
        """초고정밀 배치 파일들 처리"""
        results = {}
        
        for filename in file_list:
            tag, transcription, quality_score = self.process_audio_file_ultra(filename)
            if tag:
                results[filename] = (tag, transcription, quality_score)
        
        # 초고정밀 결과 CSV 저장
        self.save_results_csv(results)
        return results

def main():
    """메인 실행 함수"""
    transcriber = UltraPrecisionSTT()
    
    # 모든 WAV 파일 처리
    audio_files = [f for f in os.listdir(transcriber.audio_dir) if f.endswith('.wav')]
    audio_files.sort()  # 파일명 순서로 정렬
    
    print("=== 초고정밀 STT 시작 ===")
    print(f"처리할 파일 수: {len(audio_files)}")
    
    # 배치 처리
    results = transcriber.process_batch_ultra(audio_files)
    
    print("\n=== 초고정밀 처리 결과 요약 ===")
    for filename, (tag, transcription, quality_score) in results.items():
        print(f"{filename}: {tag} - {transcription[:30]}... (품질: {quality_score:.2f})")
    
    print("\n초고정밀 처리 완료! 초고정밀_STT_결과.csv 파일을 확인하세요.")

if __name__ == "__main__":
    main()
