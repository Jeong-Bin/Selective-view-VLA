"""주행 상황(기동)별 planning 성능 비교 — baseline vs selective-view.

각 run의 final eval 산출물(trajectory_predictions.jsonl, keyframe 228개의 샘플별 ADE/FDE/NPS…)을
val driving 레코드의 **원본 Lateral 라벨**(그 keyframe의 Driving decision)과 id로 조인해 기동별로 집계한다.
재학습·재평가 없이 기존 예측만 쓴다.

기동 그룹(Lateral 7종 → 4그룹):
  straight    : No lateral action
  nudge       : Slightly move left/right in the lane
  lane_change : Left/Right lane change
  turn        : Turn left/right

통계:
  - 설정별: seed마다 그룹 평균을 낸 뒤 seed 간 mean ± std.
  - baseline 대비 차이: 샘플별로 seed 평균을 낸 뒤 **같은 샘플끼리 paired 차이**, 그룹 내 샘플을
    bootstrap(10,000회)해 95% CI. 회전·차선변경은 표본이 작아 CI를 반드시 함께 본다.

Run:  python -m analysis.maneuver_breakdown [--baseline temp_base] [--metrics ade,fde,NPS,...]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from nureasoning import SFT_VAL  # noqa: E402  (학습·평가와 동일 val)

RUNS_DIR = REPO / "results" / "traj_reas"
RESULTS = REPO / "results" / "analysis"

# 설정 → seed별 예측 파일(RUNS_DIR 기준, 최종 프로토콜 keyframe n=228). 전부 S+D+CF reasoning 학습.
#   보고용 3-seed 평균(baseline NPS 58.78/ADE 1.365, Select-T 60.19/1.346)과 같은 파일을 쓴다:
#   rerun이 있는 run은 재평가 파일(<timestamp>/trajectory_rerun_predictions.jsonl), 없으면 최초 평가 파일.
_ORIG = "trajectory_predictions.jsonl"
_RERUN = "trajectory_rerun_predictions.jsonl"
CONFIGS = {
    "base": [f"20260720_192825_base-s+d+cf/{_ORIG}"],              # frame-independent, 8뷰
    "temp_base": [f"20260721_1051111_temp_base_s+d+cf/{_ORIG}",     # clip-sequential, 8뷰 (seed 12345)
                  f"20260727_113742/{_RERUN}",                      # seed 1
                  f"20260728_000025/{_RERUN}"],                     # seed 2
    "select_S": [f"20260722_112838_temp_select-S_s+d+cf/{_ORIG}",   # selective-view, student (seed 12345)
                 f"20260728_194141/{_RERUN}"],                      # seed 1
    "select_T": [f"20260723_181751/{_RERUN}",                       # selective-view, teacher (seed 12345)
                 f"20260729_070230/{_RERUN}",                       # seed 1
                 f"20260729_203455/{_RERUN}"],                      # seed 2
}
GROUPS = ("straight", "nudge", "lane_change", "turn")


# lateral_group: Driving decision.Lateral 원문 → 4그룹(없으면 None).
def lateral_group(lat: str):
    s = (lat or "").strip().lower()
    if "no lateral" in s:
        return "straight"
    if "slightly move" in s:
        return "nudge"
    if "lane change" in s:
        return "lane_change"
    if "turn" in s:
        return "turn"
    return None


# load_lateral: val driving 레코드에서 {trajectory id: (그룹, 원문 Lateral)}.
def load_lateral(val_path: Path) -> dict:
    out = {}
    for line in val_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("task") == "driving":
            lat = (r.get("output") or {}).get("lateral", "")
            out[r["id"] + "_tj"] = (lateral_group(lat), lat)
    return out


def load_preds(rel: str) -> dict:
    p = RUNS_DIR / rel
    return {r["id"]: r for r in map(json.loads, p.read_text().splitlines()) if r}


def bootstrap_ci(x: np.ndarray, n_boot: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default=str(SFT_VAL))
    ap.add_argument("--baseline", default="temp_base", choices=list(CONFIGS))
    ap.add_argument("--metrics", default="ade,fde,NPS,NC,DA,EP,CF,HL")
    args = ap.parse_args()
    metrics = args.metrics.split(",")

    lat = load_lateral(Path(args.val))
    preds = {c: [load_preds(r) for r in runs] for c, runs in CONFIGS.items()}
    ids = sorted(preds[args.baseline][0])
    for c, ps in preds.items():                            # 모든 run이 같은 keyframe 집합인지 확인
        for run, p in zip(CONFIGS[c], ps):
            if sorted(p) != ids:
                raise SystemExit(f"keyframe 집합 불일치: {run}")
    missing = [i for i in ids if i not in lat or lat[i][0] is None]
    if missing:
        raise SystemExit(f"Lateral 라벨 없는 keyframe {len(missing)}개: {missing[:3]}")
    grp = {i: lat[i][0] for i in ids}

    lines = []
    log = lines.append
    log("=" * 78)
    log(f"기동별 planning 성능 | keyframe n={len(ids)} | baseline={args.baseline}")
    log("=" * 78)
    log("기동 분포: " + ", ".join(f"{g} {sum(1 for i in ids if grp[i] == g)}" for g in GROUPS))
    log("Lateral 원문: " + ", ".join(f"{k} {v}" for k, v in Counter(lat[i][1] for i in ids).most_common()))
    log("runs: " + " | ".join(f"{c}={len(r)} seed" for c, r in CONFIGS.items()))

    for m in metrics:
        # arr[c]: (n_seed, n_sample) — 샘플 순서는 ids 고정
        arr = {c: np.array([[p[i][m] for i in ids] for p in ps], dtype=float) for c, ps in preds.items()}
        better = "낮을수록 좋음" if m in ("ade", "fde") else "높을수록 좋음"
        log("")
        log(f"── {m.upper()} ({better}) — 설정별 그룹 평균 (seed 간 mean ± std) " + "─" * 10)
        header = f"{'group':<12}{'n':>4}" + "".join(f"{c:>18}" for c in CONFIGS)
        log(header)
        for g in (*GROUPS, "all"):
            idx = np.array([g == "all" or grp[i] == g for i in ids])
            row = f"{g:<12}{idx.sum():>4}"
            for c in CONFIGS:
                per_seed = arr[c][:, idx].mean(1)
                sd = f"±{per_seed.std(ddof=1):.3f}" if len(per_seed) > 1 else "      "
                row += f"{per_seed.mean():>11.3f}{sd:>7}"
            log(row)

        log(f"   {args.baseline} 대비 차이 (paired, 샘플별 seed 평균; 95% bootstrap CI)")
        base = arr[args.baseline].mean(0)
        for c in CONFIGS:
            if c == args.baseline:
                continue
            row = f"   {c:<10}"
            for g in (*GROUPS, "all"):
                idx = np.array([g == "all" or grp[i] == g for i in ids])
                d = arr[c].mean(0)[idx] - base[idx]
                lo, hi = bootstrap_ci(d)
                sig = "*" if (lo > 0 or hi < 0) else " "
                row += f" {g}:{d.mean():+.3f}[{lo:+.2f},{hi:+.2f}]{sig}"
            log(row)
    log("")
    log("* = 95% CI가 0을 포함하지 않음. ADE/FDE는 음수가, NPS 계열은 양수가 개선.")

    text = "\n".join(lines)
    print(text)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"maneuver_breakdown_{datetime.now():%Y%m%d_%H%M%S}.log"
    out.write_text(text + "\n")
    print(f"\n-> {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
