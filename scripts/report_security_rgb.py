#!/usr/bin/env python3
"""Render completed RGB model evaluation without rerunning inference or fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from security_rgb import CLASSES
from security_rgb.model import checkpoint_digest

def render(report: dict, end_to_end: dict | None = None) -> str:
    evaluation = end_to_end or report
    test = evaluation["test"]["frame_or_image"]
    clips = evaluation["test"]["action_clip_mean_probability"]
    lines = [
        "# 보안 카메라 RGB 이미지 분류 결과", "",
        f"모델: `{report['architecture']}`, 입력 {report['image_size']}×{report['image_size']}, "
        f"학습 {report['epochs']} epoch, 검증 선택 epoch {report['best_epoch']}.", "",
        "분류는 관측된 영상 행동이며 민간인/군인 신분 또는 실제 위해 의도를 의미하지 않는다.", "",
        "평가 경로: " + ("원본 RGB → 자동 사람 영역 추출 → 분류. 단일 이미지 CLI와 같은 추론 코드를 사용했다."
                      if end_to_end else "저장된 학습 전처리 이미지 → 분류."), "",
        "## 데이터", "",
        "| 분리 | 이미지 | 일상 | 총기 휴대 | 조준 유사 | 행동 영상 수 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, counts in report["split_counts"].items():
        values = counts["classes"]
        lines.append(f"| {split} | {counts['images']} | {values['ordinary']} | {values['firearm_carrying']} | {values['aiming_like']} | {counts['action_videos']} |")
    lines += [
        "", "Firearm Actions의 사람(V)별 분리와 SOHAS의 원본 그룹 분리를 적용했다. "
        "반복 프레임은 서로 독립된 사람/장면 표본이 아니다.", "",
        "## 모델 선택과 평가", "", "각 학습 실행 안의 체크포인트 선택 규칙: " + report["selection_rule"], "",
        f"시험 이미지 정확도: **{test['top1_accuracy']:.2%}**, macro-F1: **{test['macro_f1']:.4f}**.",
        f"행동 영상별 평균 확률 정확도: {clips['top1_accuracy']:.2%} "
        f"({clips['sample_count']}개 영상), macro-F1: {clips['macro_f1']:.4f}.", "",
        "| 분류 | Precision | Recall | F1 | 시험 이미지 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in CLASSES:
        item = test["per_class"][label]
        lines.append(f"| {label} | {item['precision']:.4f} | {item['recall']:.4f} | {item['f1']:.4f} | {item['support']} |")
    if "confidence_filtered_output" in test:
        filtered = test["confidence_filtered_output"]
        accuracy = filtered["accuracy_among_classified"]
        lines += ["", f"추론 명령의 신뢰도 하한 {filtered['minimum_confidence']:.2f} 적용 시 "
                  f"분류 출력 {filtered['classified']}장, uncertain {filtered['uncertain']}장 "
                  f"(분류 coverage {filtered['coverage']:.2%}). "
                  f"분류된 표본의 정확도: {accuracy:.2%}." if accuracy is not None else "모든 입력이 uncertain이다."]
        lines += [f"신뢰도 하한을 통과한 일상→조준 출력: {filtered['ordinary_as_aiming']}장. "
                  "불확실 표본을 제외한 정확도를 전체 정확도로 해석하지 않는다."]
    ordinary = test["per_class"]["ordinary"]["support"]
    lines += [
        "", f"최대 확률 분류에서 일상→조준 오류: {test['ordinary_argmax_as_aiming_count']}/{ordinary}; "
        f"일상→총기휴대 또는 조준 오류: {test['ordinary_argmax_as_armed_count']}/{ordinary}.", "",
        "## 보정된 조준 검토 경보", "",
        f"검증 데이터로 정한 temperature={report['calibration']['temperature']:.6f}, "
        f"검토 임계값={report['alert_gate']['threshold']:.8f}.", "",
        "이 값은 사람의 검토 대상을 고르는 기준이다. 고정 임계값의 시험 결과:", "",
        "| 실제 분류 | 조준 검토 요청 | 전체 | 비율 |", "|---|---:|---:|---:|",
    ]
    for label in CLASSES:
        item = test["aiming_review_by_truth"][label]
        rate = f"{item['rate']:.2%}" if item["rate"] is not None else "N/A"
        lines.append(f"| {label} | {item['count']} | {item['support']} | {rate} |")
    lines += [
        "", "검증 오경보 목표를 만족해도 시험/현장 성능은 다를 수 있다. "
        "임계값을 올려 오경보를 줄이면 조준을 놓칠 수 있으므로 위 재현율을 함께 확인해야 한다.", "",
        f"검증에서의 조준 재현율: {report['alert_gate']['validation_aiming_recall']:.2%}. "
        "새 카메라에서의 오경보 목표 달성 또는 범행 의도 판정은 검증되지 않았다.", "",
        "## 데이터 출처별 시험", "",
        "| 출처 | 이미지 | 정확도 | 일상→조준 분류 오류 |", "|---|---:|---:|---:|",
    ]
    for source, values in evaluation["test"]["by_source"].items():
        lines.append(f"| {source} | {values['sample_count']} | {values['top1_accuracy']:.2%} | {values['ordinary_argmax_as_aiming_count']} |")
    if end_to_end:
        lines += ["", "## 실제 추론·운영자 검토", "",
                  "조준 임계값 이외에 총기 휴대, 낮은 분류 신뢰도, 사람 검출 실패, 다인 검출도 검토 사유다. "
                  "따라서 아래 전체 검토 비율과 조준 경보 오탐률은 다른 지표다.", "",
                  "| 실제 분류 | 전체 검토 요청 | uncertain | 전체 이미지 |",
                  "|---|---:|---:|---:|"]
        for label, item in end_to_end["review_queue_by_truth"].items():
            lines.append(f"| {label} | {item['human_review_required']} | {item['uncertain']} | {item['support']} |")
        timing = end_to_end["per_image_pipeline_timing_ms"]
        lines += ["", f"모델을 한 번 로드한 뒤 원본 읽기·사람 검출·분류의 p50={timing['p50']:.1f} ms, "
                  f"p95={timing['p95']:.1f} ms. 첫 이미지와 모델 로딩은 제외했다. 공유 GPU 실측이며 지연 보장이 아니다.",
                  f"저장된 JPEG 영역 평가와 원본 직접 추론의 최대 확률 분류 차이: "
                  f"{end_to_end['original_vs_cached_crop_argmax_disagreements']}/{test['sample_count']}장.", "",
                  "단일 이미지 CLI를 매번 실행하면 모델 로딩 시간이 추가된다. "
                  "상세 원본 예측은 `end_to_end_test.json`, 데이터·체크포인트 감사는 `audit.json`에 있다."]
    lines += ["", "## 한계", ""] + [f"- {item}" for item in report["limitations"]]
    lines += ["- 사람 영역 모델은 최대 area×confidence의 한 영역만 분류한다. 다른 사람을 놓칠 수 있고, 의자 등 잘못된 영역을 사람으로 선택할 수도 있다.",
              "- 기준선 시험 결과를 본 뒤 전처리 후보를 개발했으므로 실험 간 비교는 탐색적이다. 실제 설치 카메라의 새로운 인물·장면 평가가 필요하다."]
    lines += ["", "[입력·실행·라이선스 명세](../../../docs/security-rgb.md).", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/security_rgb/resnet18_regions_v1")
    args = parser.parse_args()
    report = json.loads((args.model_dir / "metrics.json").read_text())
    if report["status"] != "completed":
        raise ValueError("training has not completed")
    sidecar = json.loads((args.model_dir / "model.pt.json").read_text())
    digest = checkpoint_digest(args.model_dir / "model.pt")
    if any(digest[key] != sidecar[key] for key in digest):
        raise ValueError("checkpoint checksum differs")
    end_to_end_path = args.model_dir / "end_to_end_test.json"
    end_to_end = json.loads(end_to_end_path.read_text()) if end_to_end_path.is_file() else None
    if end_to_end and (end_to_end["status"] != "completed" or end_to_end["checkpoint_digest"] != digest):
        raise ValueError("end-to-end evaluation is incomplete or used a different checkpoint")
    path = args.model_dir / "evaluation.md"
    path.write_text(render(report, end_to_end), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
