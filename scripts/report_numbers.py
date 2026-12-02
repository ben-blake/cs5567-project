#!/usr/bin/env python3
"""Turn measured results into LaTeX macros, so no number is typed by hand.

    python scripts/report_numbers.py --results results/ --out report/numbers.tex

Reads the JSON written by the evaluation, Re-ID, training and video scripts
and emits ``\\newcommand`` definitions plus the ablation and Re-ID tables. The
report and the slides both ``\\input`` the output, so a re-run updates every
number in both documents at once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mot.tuning import cross_validate  # noqa: E402

LADDER = [
    "midterm (IoU only)",
    "midterm (IoU + Re-ID)",
    "+ Kalman motion",
    "+ tight gates",
    "+ interpolation",
    "+ Re-ID stitching (final)",
]
VARIANTS = ["final + low-score pass", "final without Re-ID"]
LABELS = {
    "midterm (IoU only)": "Midterm tracker, IoU only",
    "midterm (IoU + Re-ID)": "Midterm tracker, IoU + Re-ID",
    "+ Kalman motion": "\\quad + Kalman motion",
    "+ tight gates": "\\quad + tight online gates",
    "+ interpolation": "\\quad + interpolation, short tracks dropped",
    "+ Re-ID stitching (final)": "\\quad + Re-ID stitching (final)",
    "final + low-score pass": "Final + low-score pass",
    "final without Re-ID": "Final without Re-ID",
}


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}\\%"


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def best_long(config: dict) -> tuple[int, int]:
    """(frames held, frames on screen) for the best-covered person seen 100+ frames."""
    _, frames, coverage, *_ = max((p for p in config["per_person"] if p[1] >= 100),
                                  key=lambda p: p[2])
    return round(coverage * frames), frames


def ladder_rows(evaluation: dict) -> list[dict]:
    """Per configuration: metrics pooled over the held-out sequences."""
    rows = []
    for name in LADDER + VARIANTS:
        per_seq = [s["configs"][name] for s in evaluation["sequences"].values()
                   if name in s["configs"]]
        if not per_seq:
            continue
        coverage = [p[2] for s in per_seq for p in s["per_person"] if p[1] >= 100]
        perfect = sum(1 for s in per_seq for p in s["per_person"]
                      if p[1] >= 100 and p[3] >= 0.999 and p[4] == 0)
        rows.append({
            "name": name,
            "mota": float(np.mean([s["mota"] for s in per_seq])),
            "idf1": float(np.mean([s["idf1"] for s in per_seq])),
            "idsw": int(sum(s["id_switches"] for s in per_seq)),
            "fp": int(sum(s["false_positives"] for s in per_seq)),
            "fn": int(sum(s["misses"] for s in per_seq)),
            "recall": float(np.mean([s["recall"] for s in per_seq])),
            "median": float(np.median(coverage)) if coverage else 0.0,
            "over90": int(sum(c >= 0.9 for c in coverage)),
            "people": len(coverage),
            "perfect": perfect,
            "impure": int(sum(s["impure_tracks"] for s in per_seq)),
            "long_tracks": int(sum(s["long_tracks"] for s in per_seq)),
            "links": {k: int(sum(s["link_check"][k] for s in per_seq))
                      for k in ("correct", "wrong", "unknown")},
            "per_seq": {k: s["configs"][name] for k, s in evaluation["sequences"].items()},
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="unzipped results folder")
    parser.add_argument("--final", default="finetuned_reid_resnet18_hard_market_batch",
                        help="evaluation file stem used for the headline numbers")
    parser.add_argument("--baseline", default="coco_reid_small",
                        help="evaluation file stem reproducing the midterm system")
    parser.add_argument("--video", type=Path, required=True, help="target_<id>.json")
    parser.add_argument("--cpu-seconds-per-frame", type=float, default=2.81,
                        help="detector time on the development laptop CPU "
                             "(scripts/cache_detections.py, MOT16-09, Intel i5-1038NG7)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    ev = args.results / "outputs" / "eval"
    final = json.loads((ev / f"{args.final}.json").read_text())
    base = json.loads((ev / f"{args.baseline}.json").read_text())
    reid = json.loads((ev / "reid.json").read_text())
    tune_path = ev / f"tune_{args.final}.json"
    tune = json.loads(tune_path.read_text()) if tune_path.is_file() else None
    video = json.loads(args.video.read_text())
    ckpt = args.results / "checkpoints"
    det_log = json.loads((ckpt / "detector_finetuned.json").read_text())

    rows = ladder_rows(final)
    base_rows = {r["name"]: r for r in ladder_rows(base)}
    by = {r["name"]: r for r in rows}
    mid, fin = base_rows["midterm (IoU + Re-ID)"], by["+ Re-ID stitching (final)"]

    out = ["% Generated by scripts/report_numbers.py -- do not edit by hand."]
    m = out.append
    # Midterm, as reported at the time (docs/RESULTS.md, Colab T4).
    m(macro("MidBestCov", "94.8\\%"))
    m(macro("MidMedianCov", "22.4\\%"))
    # Headline comparison: midterm system vs final system, same held-out sequences.
    m(macro("IDFOneMid", f"{mid['idf1']:.3f}"))
    m(macro("IDFOneFinal", f"{fin['idf1']:.3f}"))
    m(macro("MOTAMid", f"{mid['mota']:.3f}"))
    m(macro("MOTAFinal", f"{fin['mota']:.3f}"))
    m(macro("CovMid", pct(mid["median"])))
    m(macro("CovFinal", pct(fin["median"])))
    m(macro("OverNinetyMid", str(mid["over90"])))
    m(macro("OverNinetyFinal", str(fin["over90"])))
    m(macro("PerfectMid", str(mid["perfect"])))
    m(macro("PerfectFinal", str(fin["perfect"])))
    m(macro("PeopleLong", str(fin["people"])))
    m(macro("IDSWMid", str(mid["idsw"])))
    m(macro("IDSWFinal", str(fin["idsw"])))
    m(macro("FPMid", f"{mid['fp']:,}"))
    m(macro("FPFinal", f"{fin['fp']:,}"))
    m(macro("FNMid", f"{mid['fn']:,}"))
    m(macro("FNFinal", f"{fin['fn']:,}"))
    m(macro("ImpureMid", f"{mid['impure']} of {mid['long_tracks']}"))
    m(macro("ImpureFinal", f"{fin['impure']} of {fin['long_tracks']}"))
    gates, interp = by["+ tight gates"], by["+ interpolation"]
    m(macro("ImpureGates", f"{gates['impure']} of {gates['long_tracks']}"))
    m(macro("ImpureInterp", f"{interp['impure']} of {interp['long_tracks']}"))
    kalman = by["+ Kalman motion"]
    m(macro("ImpureKalman", f"{kalman['impure']} of {kalman['long_tracks']}"))
    m(macro("IDSWGates", str(gates["idsw"])))
    m(macro("CovInterp", pct(interp["median"])))
    m(macro("RecallFinalTwo", f"{fin['per_seq']['MOT16-02']['recall']:.2f}"))
    m(macro("IDFOneInterp", f"{interp['idf1']:.3f}"))
    m(macro("IDSWInterp", str(interp["idsw"])))
    midtracker = by["midterm (IoU + Re-ID)"]
    m(macro("IDFOneMidTracker", f"{midtracker['idf1']:.3f}"))
    m(macro("MOTAMidTracker", f"{midtracker['mota']:.3f}"))
    m(macro("ImpureMidTracker", f"{midtracker['impure']} of {midtracker['long_tracks']}"))
    links = fin["links"]
    known = links["correct"] + links["wrong"]
    m(macro("LinksTotal", str(known + links["unknown"])))
    m(macro("LinksKnown", str(known)))
    m(macro("LinksCorrect", str(links["correct"])))
    m(macro("LinksWrong", str(links["wrong"])))
    m(macro("LinkPrecision", pct(links["correct"] / max(known, 1), 0)))
    nore, lowpass = by["final without Re-ID"], by["final + low-score pass"]
    m(macro("IDFOneNoReID", f"{nore['idf1']:.3f}"))
    m(macro("MOTANoReID", f"{nore['mota']:.3f}"))
    m(macro("IDFOneLowPass", f"{lowpass['idf1']:.3f}"))
    m(macro("MOTALowPass", f"{lowpass['mota']:.3f}"))
    for extra, tag in ((f"coco_{args.final.split('_', 1)[1]}", "CocoDet"),
                       ("finetuned_reid_small", "SmallReID")):
        path = ev / f"{extra}.json"
        if path.is_file():
            row = {r["name"]: r for r in ladder_rows(json.loads(path.read_text()))}[
                "+ Re-ID stitching (final)"]
            m(macro(f"IDFOne{tag}", f"{row['idf1']:.3f}"))
            m(macro(f"MOTA{tag}", f"{row['mota']:.3f}"))

    # Best person on each held-out sequence, final system.
    for seq, entry in final["sequences"].items():
        key = seq.replace("MOT16-", "")
        tag = {"02": "Two", "09": "Nine", "11": "Eleven"}[key]
        covered, total = best_long(entry["configs"]["+ Re-ID stitching (final)"])
        m(macro(f"Best{tag}", pct(covered / total)))
        m(macro(f"BestFrames{tag}", f"{covered}/{total}"))

    # Detection.
    for name, data in (("Coco", base), ("Fine", final)):
        recalls = [s["detection"]["0.7"]["recall"] for s in data["sequences"].values()]
        precisions = [s["detection"]["0.7"]["precision"] for s in data["sequences"].values()]
        m(macro(f"Recall{name}", f"{np.mean(recalls):.3f}"))
        m(macro(f"Precision{name}", f"{np.mean(precisions):.3f}"))
        seconds = [s["detector_seconds_per_frame"] for s in data["sequences"].values()]
        m(macro(f"SecPerFrame{name}", f"{np.mean(seconds):.3f}"))
    p = det_log["parameters"]
    m(macro("DetTrainable", f"{p['trainable'] / 1e6:.1f}\\,M"))
    m(macro("DetTotal", f"{p['total'] / 1e6:.1f}\\,M"))
    m(macro("DetFrames", f"{det_log['frames']:,}"))
    m(macro("DetEpochs", str(det_log["epochs"])))
    m(macro("DetLossFirst", f"{det_log['history'][0]['total']:.3f}"))
    m(macro("DetLossLast", f"{det_log['history'][-1]['total']:.3f}"))

    # Re-ID.
    for key, label in (("reid_small (untrained)", "SmallUntrained"), ("reid_small", "SmallNaive"),
                       ("reid_small_hard", "SmallHard"),
                       ("reid_resnet18 (untrained)", "ResUntrained"),
                       ("reid_resnet18", "ResNaive"), ("reid_resnet18_hard", "ResHard"),
                       ("reid_resnet18_hard_market", "ResMarket"),
                       ("reid_resnet18_hard_batch", "ResBatch"),
                       ("reid_resnet18_hard_market_batch", "ResFinal")):
        if key not in reid:
            continue
        r = reid[key]
        m(macro(f"RankOne{label}", f"{r['rank1']:.3f}"))
        m(macro(f"MAP{label}", f"{r['mAP']:.3f}"))
        m(macro(f"Pair{label}", f"{r['pair_accuracy']:.3f}"))
    untrained = [v for k, v in reid.items() if k.endswith("(untrained)")]
    m(macro("UntrainedRankOne", f"{min(u['rank1'] for u in untrained):.2f}--"
                                f"{max(u['rank1'] for u in untrained):.2f}"))
    m(macro("UntrainedMAP", f"{min(u['mAP'] for u in untrained):.2f}--"
                            f"{max(u['mAP'] for u in untrained):.2f}"))
    # The first, flawed protocol: near-duplicate crops counted as matches.
    first_run = json.loads((ckpt / "reid_small.json").read_text())["before"]
    m(macro("RankOneDuplicates", f"{first_run['rank1']:.2f}"))
    m(macro("ReIDSmallParams", f"{reid['reid_small']['parameters'] / 1e6:.1f}\\,M"))
    m(macro("ReIDResParams", f"{reid['reid_resnet18']['parameters'] / 1e6:.1f}\\,M"))
    m(macro("ReIDQueries", f"{reid['reid_small']['queries']:,}"))
    m(macro("ReIDIdentities", str(reid["reid_small"]["identities"])))

    # Video.
    m(macro("TestSeq", video["sequence"].replace("MOT16-", "")))
    m(macro("TargetID", str(video["target"])))
    m(macro("TargetFrames", str(video["target_boxes_in_video"])))
    m(macro("TargetInterp", str(video["target_interpolated_in_video"])))
    m(macro("TargetFirst", str(video["target_first_frame"])))
    m(macro("TargetLast", str(video["target_last_frame"])))
    m(macro("TargetStitches", str(len(video["stitches_into_target"]))))
    gaps = [str(link["gap"]) for link in video["stitches_into_target"]]
    m(macro("TargetGaps", " and ".join([", ".join(gaps[:-1]), gaps[-1]] if len(gaps) > 1
                                       else gaps)))
    # Runs of interpolated frames, merging runs separated by up to 3 detections.
    target_rows = [line.split(",") for line in
                   args.video.with_suffix(".csv").read_text().splitlines()[1:]]
    interpolated = [int(r[0]) for r in target_rows if r[6] == "1"]
    spans: list[list[int]] = []
    for frame in interpolated:
        if spans and frame - spans[-1][1] <= 4:
            spans[-1][1] = frame
        else:
            spans.append([frame, frame])
    text = [f"{a}--{b}" for a, b in spans]
    m(macro("TargetInterpSpans", ", ".join(text[:-1]) + " and " + text[-1]
            if len(text) > 1 else "".join(text)))
    m(macro("VideoFrames", str(video["video_frames"])))
    m(macro("VideoSeconds", f"{video['video_frames'] / video['fps']:.1f}"))

    # Speed: one clean run of scripts/benchmark_speed.py.
    speed = json.loads((ev / "speed_cuda.json").read_text())
    m(macro("DetectMsPerFrame", f"{1000 * speed['detect_seconds_per_frame']:.0f}"))
    m(macro("EmbedMsPerFrame", f"{1000 * speed['embed_seconds_per_frame']:.0f}"))
    m(macro("TrackerMsPerFrame", f"{1000 * speed['track_seconds_per_frame']:.1f}"))
    m(macro("PipelineFPS", f"{speed['frames_per_second']:.1f}"))
    m(macro("GPUName", speed["gpu"].replace("NVIDIA ", "").replace("-SXM4-80GB", " (80\\,GB)")))
    m(macro("TorchVersion", speed["torch"].split("+")[0]))
    m(macro("SpeedSequence", speed["sequence"]))
    m(macro("CPUSecPerFrame", f"{args.cpu_seconds_per_frame:.1f}"))

    # Ablation table.
    def row(label: str, r: dict, bold: bool = False) -> str:
        f = (lambda v: f"\\textbf{{{v}}}") if bold else (lambda v: v)
        cells = [label, f"{r['mota']:.3f}", f"{r['idf1']:.3f}", str(r["idsw"]),
                 pct(r["median"]), f"{r['over90']}/{r['people']}",
                 f"{r['impure']}/{r['long_tracks']}"]
        return " & ".join(f(c) for c in cells) + " \\\\"

    table = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
             "Configuration & MOTA & IDF1 & IDSW & Median cov. & $\\ge$90\\% & Shared \\\\",
             "\\midrule",
             row("Midterm system (COCO detector, random-pair Re-ID)", mid), "\\midrule"]
    for r in rows:
        if r["name"] in LADDER:
            table.append(row(LABELS[r["name"]], r, bold=r["name"].endswith("(final)")))
    table.append("\\midrule")
    table += [row(LABELS[name], by[name]) for name in VARIANTS]
    table += ["\\bottomrule", "\\end{tabular}"]
    (args.out.parent / "table_ablation.tex").write_text("\n".join(table) + "\n")

    # Per-sequence table for the final system.
    seq_t = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
             "Sequence & MOTA & MOTP & IDF1 & Rec. & Prec. & Best \\\\", "\\midrule"]
    for seq, c in fin["per_seq"].items():
        covered, total = best_long(c)
        seq_t.append(f"{seq.replace('MOT16-', '')} & {c['mota']:.3f} & {c['motp']:.3f} & "
                     f"{c['idf1']:.3f} & "
                     f"{c['recall']:.3f} & {c['precision']:.3f} & "
                     f"{covered}/{total} \\\\")
    seq_t += ["\\bottomrule", "\\end{tabular}"]
    (args.out.parent / "table_sequences.tex").write_text("\n".join(seq_t) + "\n")

    # Re-ID table: the same two architectures, untrained, naive pairs, hard pairs.
    reid_rows = [
        ("Small CNN, untrained", "reid_small (untrained)"),
        ("Small CNN, random pairs", "reid_small"),
        ("Small CNN, same-scene pairs", "reid_small_hard"),
        ("ResNet-18, untrained head", "reid_resnet18 (untrained)"),
        ("ResNet-18, random pairs", "reid_resnet18"),
        ("ResNet-18, same-scene pairs", "reid_resnet18_hard"),
        ("\\quad + Market-1501", "reid_resnet18_hard_market"),
        ("ResNet-18, all-pairs batches", "reid_resnet18_hard_batch"),
        ("\\quad + Market-1501 (final)", "reid_resnet18_hard_market_batch"),
    ]
    for name, compact in (("table_reid.tex", False), ("table_reid_slides.tex", True)):
        t = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
             "Branch, training & Pair acc. & Rank-1 & mAP \\\\", "\\midrule"]
        for label, key in reid_rows:
            if key not in reid or (compact and "untrained" in key and "small" in key):
                continue
            r = reid[key]
            t.append(f"{label} & {r['pair_accuracy']:.3f} & {r['rank1']:.3f} & {r['mAP']:.3f} \\\\")
        t += ["\\bottomrule", "\\end{tabular}"]
        (args.out.parent / name).write_text("\n".join(t) + "\n")

    # Leave-one-sequence-out: choose on two held-out sequences, score on the third.
    if tune:
        cv = cross_validate(tune["rows"], list(tune["grid"]))["aggregate"]
        m(macro("CVIDFOne", f"{cv['cv_mean_idf1']:.3f}"))
        m(macro("CVMOTA", f"{cv['cv_mean_mota']:.3f}"))
        m(macro("CVIDSW", str(cv["cv_total_idsw"])))
        m(macro("CVShared", f"{cv['cv_total_impure']} of {cv['cv_total_long_tracks']}"))
        m(macro("CVLinksWrong", str(cv["cv_links_wrong"])))
        m(macro("CVLinksKnown", str(cv["cv_links_correct"] + cv["cv_links_wrong"])))

    # Interpolated boxes against ground truth.
    interp_path = ev / f"interpolation_{args.final}.json"
    if interp_path.is_file():
        interp = json.loads(interp_path.read_text())
        pooled = interp["pooled"]
        m(macro("InterpJudged", f"{pooled['judged']:,}"))
        m(macro("InterpHit", pct(pooled["hit_rate"], 0)))
        m(macro("InterpIoU", f"{pooled['mean_iou']:.2f}"))
        m(macro("InterpDetHit", pct(pooled["detected_hit_rate"], 0)))
        m(macro("InterpVisibility", f"{pooled['mean_visibility']:.2f}"))
        for span, tag in (("1-10", "Short"), ("11-20", "Mid"), ("21-40", "Long")):
            m(macro(f"InterpHit{tag}", pct(pooled["by_gap"][span]["hit_rate"], 0)))
            m(macro(f"InterpJudged{tag}", f"{pooled['by_gap'][span]['judged']:,}"))
        for seq, tag in (("MOT16-02", "Two"), ("MOT16-09", "Nine"), ("MOT16-11", "Eleven")):
            m(macro(f"InterpHit{tag}", pct(interp["sequences"][seq]["hit_rate"], 0)))

    # Stitching safeguards, online settings fixed at the shipped values.
    stitch_path = ev / f"tune_stitch_{args.final}.json"
    if stitch_path.is_file():
        stitch = json.loads(stitch_path.read_text())

        def setting(distance, margin, assignment, summary=stitch["summary"]):
            return next(s for s in summary if s["stitch_distance"] == distance
                        and s["ambiguity_margin"] == margin and s["assignment"] == assignment)

        def precision(s):
            return pct(s["links_correct"] / max(1, s["links_correct"] + s["links_wrong"]), 0)

        margin = setting(0.25, 0.02, "greedy")
        m(macro("MarginIDF", f"{margin['idf1']:.3f}"))
        m(macro("MarginMOTA", f"{margin['mota']:.3f}"))
        m(macro("MarginShared", f"{margin['impure']} of {margin['long_tracks']}"))
        m(macro("MarginLinksWrong", str(margin["links_wrong"])))
        m(macro("MarginLinksCorrect", str(margin["links_correct"])))
        m(macro("MarginPrecision", precision(margin)))
        widest = setting(0.25, 0.1, "greedy")
        m(macro("WideMarginIDF", f"{widest['idf1']:.3f}"))
        m(macro("WideMarginPrecision", precision(widest)))
        hungarian = setting(0.25, 0.0, "hungarian")
        m(macro("HungarianIDF", f"{hungarian['idf1']:.3f}"))
        m(macro("HungarianMOTA", f"{hungarian['mota']:.3f}"))
        m(macro("StitchConfigs", str(len(stitch["summary"]))))
        stitch_cv = cross_validate(stitch["rows"], list(stitch["grid"]))["aggregate"]
        m(macro("StitchCVIDF", f"{stitch_cv['cv_mean_idf1']:.3f}"))
        flip_path = ev / f"tune_stitch_{args.final}_flip.json"
        if flip_path.is_file():
            flip = json.loads(flip_path.read_text())
            m(macro("FlipIDF", f"{setting(0.25, 0.0, 'greedy', flip['summary'])['idf1']:.3f}"))
            m(macro("FlipBestIDF", f"{max(s['idf1'] for s in flip['summary']):.3f}"))

    flip_reid = ev / "reid_flip.json"
    if flip_reid.is_file():
        r = json.loads(flip_reid.read_text())[args.final.split("_", 1)[1]]
        m(macro("RankOneFlip", f"{r['rank1']:.3f}"))
        m(macro("MAPFlip", f"{r['mAP']:.3f}"))

    if tune:
        best = tune["chosen"]
        m(macro("TuneConfigs", str(len(tune["summary"]))))
        m(macro("TuneNearBest", str(tune["near_best"])))
        m(macro("TuneBestIDF", f"{tune['summary'][0]['idf1']:.3f}"))
        m(macro("TuneIoU", f"{best['iou_threshold']:.1f}"))
        m(macro("TuneAge", str(best["max_age"])))
        m(macro("TuneGate", f"{best['online_appearance_gate']:.1f}"))
        m(macro("StitchApp", f"{best['stitch_distance']:.2f}"))

    args.out.write_text("\n".join(out) + "\n")
    print(f"wrote {args.out} ({len(out) - 1} macros) and tables")


if __name__ == "__main__":
    main()
