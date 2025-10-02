#!/usr/bin/env python3
"""
STT 결과 자동 채점 스크립트
CSV 파일의 전사결과와 검수를 비교하여 품질 점수 산출
"""

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime
from difflib import SequenceMatcher
from typing import Dict, List, Tuple

def normalize_text(text: str) -> str:
    """텍스트 정규화: 공백 축약, 기호 통일, 양끝 공백 제거"""
    import pandas as pd
    if not text or pd.isna(text):
        return ""
    
    # 공백 정규화
    text = re.sub(r'\s+', ' ', str(text).strip())
    
    # 기본적인 기호 통일 (필요시 확장)
    text = text.replace('，', ',').replace('。', '.')
    
    return text

def calculate_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate 계산"""
    if not reference:
        return 1.0 if hypothesis else 0.0
    
    # 간단한 편집거리 계산
    m, n = len(reference), len(hypothesis)
    if m == 0:
        return 1.0 if n > 0 else 0.0
    if n == 0:
        return 1.0
    
    # DP 테이블
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    # 초기화
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    # 편집거리 계산
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if reference[i-1] == hypothesis[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    
    return dp[m][n] / len(reference)

def calculate_token_similarity(reference: str, hypothesis: str) -> float:
    """토큰 유사도 계산 (0-100)"""
    if not reference and not hypothesis:
        return 100.0
    if not reference or not hypothesis:
        return 0.0
    
    return SequenceMatcher(None, reference, hypothesis).ratio() * 100

def determine_match_type(reference: str, hypothesis: str, cer: float, token_sim: float) -> str:
    """매치 타입 결정"""
    if not reference and not hypothesis:
        return "empty"
    if not reference or not hypothesis:
        return "empty"
    
    if cer == 0.0:
        return "exact"
    elif cer <= 0.1 or token_sim >= 90:
        return "near"
    else:
        return "mismatch"

def check_tag_consistency(tag: str, reference: str, hypothesis: str) -> str:
    """태깅 일치성 확인"""
    if not tag:
        return "ok"
    
    is_no_speech = tag.lower() in ['no_speech', 'skip']
    has_reference = bool(reference and reference.strip())
    has_hypothesis = bool(hypothesis and hypothesis.strip())
    
    if is_no_speech and (has_reference or has_hypothesis):
        return "mismatch"
    elif not is_no_speech and not has_reference and not has_hypothesis:
        return "mismatch"
    else:
        return "ok"

def calculate_quality_score(cer: float, token_sim: float, tag_consistency: str) -> float:
    """품질 점수 계산"""
    base_score = 1.0 - cer
    
    # 페널티 적용
    penalty = 0.0
    if token_sim < 70:
        penalty += 0.10
    if tag_consistency == "mismatch":
        penalty += 0.15
    
    return max(0.0, min(1.0, base_score - penalty))

def determine_decision(quality_score: float, accept_threshold: float, review_threshold: float) -> str:
    """판정 결정"""
    if quality_score >= accept_threshold:
        return "accept"
    elif quality_score >= review_threshold:
        return "review"
    else:
        return "reject"

def process_csv(input_file: str, output_file: str, use_tagging: bool = False, 
                accept_threshold: float = 0.90, review_threshold: float = 0.70) -> Dict:
    """CSV 파일 처리 및 채점"""
    
    import pandas as pd
    
    # CSV 읽기
    df = pd.read_csv(input_file)
    
    results = []
    stats = {
        'total_files': len(df),
        'exact_matches': 0,
        'near_matches': 0,
        'mismatches': 0,
        'empty_files': 0,
        'accept_count': 0,
        'review_count': 0,
        'reject_count': 0,
        'avg_cer': 0.0,
        'avg_quality': 0.0,
        'avg_token_sim': 0.0
    }
    
    for _, row in df.iterrows():
        filename = row.get('파일명', '')
        tag = row.get('태깅', '')
        hypothesis = normalize_text(row.get('전사결과', ''))
        reference = normalize_text(row.get('검수', ''))
        
        # 지표 계산
        cer = calculate_cer(reference, hypothesis)
        token_sim = calculate_token_similarity(reference, hypothesis)
        match_type = determine_match_type(reference, hypothesis, cer, token_sim)
        
        # 태깅 일치성 확인
        tag_consistency = "ok"
        if use_tagging:
            tag_consistency = check_tag_consistency(tag, reference, hypothesis)
        
        # 품질 점수 및 판정
        quality_score = calculate_quality_score(cer, token_sim, tag_consistency)
        decision = determine_decision(quality_score, accept_threshold, review_threshold)
        
        # 노트 생성
        notes = []
        if match_type == "empty":
            notes.append("빈 파일")
        if tag_consistency == "mismatch":
            notes.append("태깅 불일치")
        if token_sim < 70:
            notes.append("토큰 유사도 낮음")
        if cer > 0.3:
            notes.append("CER 높음")
        
        # 결과 저장
        result_row = {
            '파일명': filename,
            '태깅': tag,
            '전사결과': hypothesis,
            '검수': reference,
            '품질점수': f"{quality_score:.2f}",
            '처리일시': row.get('처리일시', ''),
            'match_type': match_type,
            'cer': f"{cer:.3f}",
            'token_similarity': f"{token_sim:.1f}",
            'tag_consistency': tag_consistency,
            'decision': decision,
            'notes': '; '.join(notes) if notes else ''
        }
        results.append(result_row)
        
        # 통계 업데이트
        stats['avg_cer'] += cer
        stats['avg_quality'] += quality_score
        stats['avg_token_sim'] += token_sim
        
        if match_type == "exact":
            stats['exact_matches'] += 1
        elif match_type == "near":
            stats['near_matches'] += 1
        elif match_type == "mismatch":
            stats['mismatches'] += 1
        else:
            stats['empty_files'] += 1
            
        if decision == "accept":
            stats['accept_count'] += 1
        elif decision == "review":
            stats['review_count'] += 1
        else:
            stats['reject_count'] += 1
    
    # 평균 계산
    if stats['total_files'] > 0:
        stats['avg_cer'] /= stats['total_files']
        stats['avg_quality'] /= stats['total_files']
        stats['avg_token_sim'] /= stats['total_files']
    
    # 결과 CSV 저장
    result_df = pd.DataFrame(results)
    result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    return stats

def update_summary(summary_file: str, stats: Dict, config: Dict = None):
    """요약 파일 업데이트"""
    summary_data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_files': stats['total_files'],
        'avg_cer': f"{stats['avg_cer']:.3f}",
        'avg_quality': f"{stats['avg_quality']:.3f}",
        'avg_token_sim': f"{stats['avg_token_sim']:.1f}",
        'exact_matches': stats['exact_matches'],
        'near_matches': stats['near_matches'],
        'mismatches': stats['mismatches'],
        'empty_files': stats['empty_files'],
        'accept_rate': f"{stats['accept_count']/stats['total_files']*100:.1f}%" if stats['total_files'] > 0 else "0%",
        'review_rate': f"{stats['review_count']/stats['total_files']*100:.1f}%" if stats['total_files'] > 0 else "0%",
        'reject_rate': f"{stats['reject_count']/stats['total_files']*100:.1f}%" if stats['total_files'] > 0 else "0%"
    }
    
    if config:
        summary_data.update(config)
    
    # 기존 요약 파일이 있으면 추가, 없으면 새로 생성
    if os.path.exists(summary_file):
        try:
            existing_df = pd.read_csv(summary_file)
            new_row = pd.DataFrame([summary_data])
            updated_df = pd.concat([existing_df, new_row], ignore_index=True)
            updated_df.to_csv(summary_file, index=False, encoding='utf-8-sig')
        except:
            # 파일이 손상된 경우 새로 생성
            pd.DataFrame([summary_data]).to_csv(summary_file, index=False, encoding='utf-8-sig')
    else:
        # 디렉토리 생성
        os.makedirs(os.path.dirname(summary_file), exist_ok=True)
        pd.DataFrame([summary_data]).to_csv(summary_file, index=False, encoding='utf-8-sig')

def main():
    parser = argparse.ArgumentParser(description='STT 결과 자동 채점')
    parser.add_argument('--input', required=True, help='입력 CSV 파일')
    parser.add_argument('--output', required=True, help='출력 CSV 파일')
    parser.add_argument('--use-tagging', choices=['true', 'false'], default='false', 
                       help='태깅 일치성 확인 여부')
    parser.add_argument('--summary', help='요약 파일 경로 (선택)')
    parser.add_argument('--accept', type=float, default=0.90, help='Accept 임계값')
    parser.add_argument('--review', type=float, default=0.70, help='Review 임계값')
    
    args = parser.parse_args()
    
    # pandas 임포트
    import pandas as pd
    
    use_tagging = args.use_tagging == 'true'
    
    print(f"채점 시작: {args.input} -> {args.output}")
    print(f"태깅 확인: {use_tagging}")
    print(f"임계값: Accept={args.accept}, Review={args.review}")
    
    try:
        stats = process_csv(args.input, args.output, use_tagging, args.accept, args.review)
        
        print(f"\n=== 채점 결과 ===")
        print(f"총 파일: {stats['total_files']}")
        print(f"평균 CER: {stats['avg_cer']:.3f}")
        print(f"평균 품질점수: {stats['avg_quality']:.3f}")
        print(f"평균 토큰 유사도: {stats['avg_token_sim']:.1f}")
        print(f"Accept: {stats['accept_count']} ({stats['accept_count']/stats['total_files']*100:.1f}%)")
        print(f"Review: {stats['review_count']} ({stats['review_count']/stats['total_files']*100:.1f}%)")
        print(f"Reject: {stats['reject_count']} ({stats['reject_count']/stats['total_files']*100:.1f}%)")
        
        if args.summary:
            update_summary(args.summary, stats)
            print(f"요약 파일 업데이트: {args.summary}")
        
        print(f"채점 완료: {args.output}")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
