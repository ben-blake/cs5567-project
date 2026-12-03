# Results

Two sets of results live here. **Final results** come first and are what the
report and final presentation use. The **midterm results** follow, unchanged,
because the report's challenges section refers to them.

Every final number is generated from the JSON under [`report/data/`](../report/data/)
by `scripts/report_numbers.py`; `tests/test_final_claims.py` fails if this
repository's report, slides and data disagree.

---

## Final results

Measured on Google Colab (A100, 80 GB). Detector: Faster R-CNN with heads
fine-tuned on MOT16-04/05/10/13. Re-ID: Siamese ResNet-18 trained on crops from
those sequences plus Market-1501. Held-out sequences, never trained on:
**MOT16-02, 09, 11**. Metrics from py-motmetrics 1.4.0 at IoU >= 0.5, with
predictions on distractor classes neither rewarded nor penalised.

Reproduce with [`notebooks/final.ipynb`](../notebooks/final.ipynb).

### Headline

| Measure (mean over held-out sequences unless noted) | Midterm system | Final system |
| --- | --- | --- |
| IDF1 | 0.460 | **0.627** |
| MOTA | 0.440 | **0.548** |
| ID switches (total) | 243 | **129** |
| Median per-person coverage (94 people on screen 100+ frames) | 36.1% | **49.7%** |
| People held by one ID for >= 90% of their frames | 7 / 94 | **20 / 94** |
| Long tracks shared between two people | 31 / 128 | 23 / 130 |

"Midterm system" is the midterm configuration (COCO detector, small Re-ID
network trained on random pairs, IoU + appearance tracker) re-run under the
final protocol, so the comparison is like for like.

Best-covered person on each held-out sequence: 245/248 frames (MOT16-02),
379/382 (MOT16-09), 897/900 (MOT16-11). Only 5 of 94 people keep one ID with no
switch on every frame in which they are visible. **A few people are held throughout;
most for only part of their time on screen.**

### Ablation: one change at a time

Fine-tuned detector and final Re-ID network throughout.

| Configuration | MOTA | IDF1 | IDSW | Median cov. | >= 90% | Shared tracks |
| --- | --- | --- | --- | --- | --- | --- |
| Midterm tracker, IoU only | 0.515 | 0.469 | 322 | 34.8% | 7/94 | 48/136 |
| Midterm tracker, IoU + Re-ID | 0.515 | 0.484 | 312 | 37.5% | 9/94 | 40/133 |
| + Kalman motion | 0.517 | 0.487 | 303 | 37.9% | 8/94 | 33/137 |
| + tight online gates | 0.519 | 0.493 | 327 | 35.3% | 7/94 | 9/143 |
| + interpolation, short tracks dropped | 0.529 | 0.507 | 125 | 35.5% | 7/94 | 7/153 |
| **+ Re-ID stitching (final)** | **0.548** | **0.627** | **129** | **49.7%** | **20/94** | **23/130** |
| Final + low-score pass (ByteTrack) | 0.508 | 0.621 | 169 | 48.5% | 19/94 | 22/133 |
| Final without Re-ID | 0.533 | 0.505 | 130 | 37.3% | 8/94 | 13/151 |

What this says:

- **Tight online gates** barely move MOTA or IDF1 but cut shared tracks from
  33 to 9. Tracklets become short but pure, which is what makes stitching safe
  enough to use.
- **Stitching** gives the largest gain and has a visible cost: shared tracks
  rise again to 23.
- **Re-ID now matters.** Removing it costs 0.12 IDF1. The midterm conclusion,
  that it changed nothing, no longer holds.
- **ByteTrack's low-score pass did not help** with this detector and is
  disabled.

### How good are the stitches?

Every stitch on the held-out sequences that can be judged was checked against ground truth: is the
person under the end of the earlier tracklet the person under the start of the
later one?

| | Links |
| --- | --- |
| Correct | 125 |
| Wrong (joins two different people) | 51 |
| Cannot be judged (one end on a distractor or false positive) | 154 |
| **Precision among those that can be judged** | **71%** |

This is the system's main weakness. Stitching is worth its errors on average,
but any individual long track may contain a wrong link, which is why the
video's target is verified by eye.

### Detection

| Held-out, score >= 0.7 | COCO-pretrained | Fine-tuned heads |
| --- | --- | --- |
| Recall | 0.602 | 0.616 |
| Precision | 0.778 | 0.858 |

14.5 M of 41.3 M parameters trained, 3,291 frames, 4 epochs, training loss
0.573 to 0.453. Fine-tuning made the detector more precise at almost the same
recall. It did not find many more small, occluded people, which is what we had
hoped for. Recall on crowded MOT16-02 is still 0.48.

### Re-identification

121 held-out people, 2,574 queries. Rank-1 and mAP exclude same-person crops
within 60 frames, which are near-duplicates. Pair accuracy is on hard pairs
(same-sequence negatives, positives at least 60 frames apart).

| Branch, training | Pair acc. | Rank-1 | mAP |
| --- | --- | --- | --- |
| Small CNN, untrained | 0.527 | 0.380 | 0.234 |
| Small CNN, random pairs (midterm) | 0.830 | 0.296 | 0.220 |
| Small CNN, same-scene pairs | 0.856 | 0.317 | 0.244 |
| ResNet-18, untrained head | 0.600 | 0.377 | 0.202 |
| ResNet-18, random pairs | 0.713 | 0.161 | 0.080 |
| ResNet-18, same-scene pairs | 0.779 | 0.199 | 0.130 |
| ... + Market-1501 | 0.852 | 0.335 | 0.211 |
| ResNet-18, all-pairs batches | 0.757 | 0.254 | 0.169 |
| **... + Market-1501 (final)** | 0.828 | **0.424** | **0.326** |

Training on random pairs *lowers* retrieval below an untrained network while
pair accuracy rises: the network learns to recognise the scene, because a
positive pair always shares one and a random negative usually does not. Even
the final model clearly beats an untrained network only in mAP (0.326 against
0.20-0.23); its rank-1 of 0.42 is modestly above the untrained 0.37-0.40. It is
useful as a veto and as one gate among several, not as a decision-maker.

### How the tracker parameters were chosen

`scripts/tune_tracker.py` scored 288 configurations on the held-out sequences.
Nine came within 0.005 of the best mean IDF1 (0.632); of those we took the one
with the fewest shared tracks:

| Parameter | Value |
| --- | --- |
| Overlap needed for an online match (IoU with the Kalman prediction) | 0.6 |
| Appearance distance that vetoes an online match | 0.2 |
| Frames a lost track stays matchable online | 5 |
| Low-score second pass | off |
| Appearance distance allowed for a stitch | 0.25 |
| Interpolation limit / minimum track length | 40 / 15 frames |

**The search used the same held-out sequences these results are reported on**,
so the final row is optimistic by whatever the search over-fitted. No
parameter was fitted on the test sequence, but it did influence the design:
inspecting an earlier test video is what revealed identity merges (see
"Candidates that were rejected" below), which led to the shared-track measure
and the tie-break.

### Checking our own claims

Three checks added after the main results, each deciding by a rule fixed before
the numbers were in.

**Cross-validation.** The parameters were tuned on the sequences reported. Choosing
with the same rule on two of them and scoring on the third (leave one sequence
out, `scripts/cross_validate_tuning.py`):

| | In-sample | Cross-validated |
| --- | --- | --- |
| IDF1 (mean) | 0.627 | **0.608** |
| MOTA (mean) | 0.548 | **0.520** |
| ID switches | 129 | 150 |
| Shared tracks | 23 / 130 | 28 / 136 |

The fair estimate for new footage is the cross-validated one, still far above the
midterm system's 0.460 / 0.440.

**How far can a dashed box be trusted?** On the held-out sequences, where ground
truth shows the occluded person (`scripts/interpolation_accuracy.py`):

| | Interpolated boxes | Hit rate (IoU >= 0.5) |
| --- | --- | --- |
| Pooled | 3,299 judged | **56%** (detected boxes on the same tracks: 89%) |
| MOT16-02 (crowded) | | 49% |
| MOT16-09 | | 85% |
| MOT16-11 (moving camera) | | 64% |
| Gaps of 1-10 / 11-20 / 21-40 frames | 1,050 / 536 / 1,713 | 58% / 76% / 49% |

Mean annotated visibility over these frames is 0.31, so they are genuine
occlusions. Dashed boxes are estimates, right more often than not.

**Safeguards against wrong links** (`tune_tracker.py --stage stitch`, online
settings fixed, 40 configurations):

| Stitching | IDF1 | MOTA | Shared | Wrong links | Link precision |
| --- | --- | --- | --- | --- | --- |
| **Shipped (greedy, no margin)** | **0.627** | 0.548 | 23/130 | 51 | 71% |
| Ambiguity margin 0.02 | 0.587 | 0.556 | 12/147 | 19 | 81% |
| Ambiguity margin 0.1 | 0.574 | 0.551 | 10/145 | 6 | 88% |
| Hungarian, no margin | 0.626 | 0.532 | 26/132 | 51 | 72% |

A margin trades IDF1 for purity. Cross-validated, searching over these settings
gives IDF1 0.621, below keeping the shipped ones, so they ship disabled.

**Flip test-time augmentation** (each crop embedded with its mirror image): rank-1
0.424 to 0.460 and mAP 0.326 to 0.343, but tracking IDF1 falls to 0.614 at the
shipped settings (0.620 at best). Off.

None of these changed the shipped system, so the video and its verification stand.

### Speed

MOT16-09, 1920x1080, A100: detection 53 ms/frame, Re-ID embedding 26 ms,
tracker and offline stage 2.2 ms on one CPU core. **12.3 FPS** end to end,
excluding rendering. On a laptop CPU (Intel i5-1038NG7) the detector takes
2.8 s/frame. The system is offline by design: stitching needs the whole
sequence.

### Final video

| | |
| --- | --- |
| Sequence | **MOT16-08** (test split; stationary camera on a crowded pedestrian street) |
| Target | **track ID 3**: grey hooded top, blue shoulder bag, black trousers with a white stripe |
| Frames | 1 to 625 of 625 (20.8 s at 30 fps), **a box with the same ID in every frame** |
| Occlusions | two, by passers-by; the track is rejoined by 2 stitches (gaps of 8 and 22 frames) |
| Interpolated boxes | 36 of 625 (frames 56-62, 424-452, 620-624), drawn dashed and labelled |
| Files | `outputs/final/MOT16-08/MOT16-08_target3_only.mp4` (target only, the deliverable) and `MOT16-08_target3_tracking.mp4` (all tracks in grey); same run, not committed |

**How the target was chosen.** MOT16-08 was picked as a representative test
sequence: static camera, moderate density, frequent crossings. The rule was
fixed beforehand: the longest final track that passes through an occlusion,
accepted only if every frame passes inspection. `scripts/final_video.py`
writes a contact sheet of the target's crop in every frame
([`report/data/outputs/final/MOT16-08/`](../report/data/outputs/final/MOT16-08/)),
and all 625 crops were checked by eye.

**Candidates that were rejected.** Under an earlier configuration (30-frame
track lifetime, IoU gate 0.3) the same rule picked two targets that failed
inspection: one walked into deep shade at the frame edge where the box could
not be verified, and one turned out to be three different people under one ID.
Those failures are what led to the shared-track and link-precision measures and
to the tight online gates. Under the final configuration the rule's first
choice passes.

There is no ground truth for the test split, so the claim about this video
rests on inspection, not on a metric.

### Known limitations

- 23 of 130 long tracks are still shared between people; 51 of 176 checkable
  stitches are wrong.
- The Re-ID embedding is weak (rank-1 0.42).
- Detection recall caps crowded scenes.
- Tracker parameters were tuned on the sequences reported (cross-validated IDF1
  0.608 vs 0.627).
- Interpolated boxes are on the hidden person 56% of the time on held-out data.
- One test target, verified by eye.

---

## Midterm results

Measured in Colab on a T4. Sequence MOT16-02, 600 frames, COCO-pretrained
detector with **no fine-tuning**, Siamese re-identification trained for 8 epochs
on crops cut from MOT16 ground truth.

Reproduce with `notebooks/midterm_demo.ipynb`.

---

## Headline

| Measure | Value |
| --- | --- |
| Best coverage of one real person by a single ID | **218 / 230 frames (94.8%)** |
| Median coverage across 44 people visible 100+ frames | 22.4% |
| MOTA / MOTP | 0.232 / 0.792 |
| Re-ID pair accuracy | 0.535 before training, **0.932** after |
| Throughput | 4.0 FPS (600 frames in 149 s) |
| Detector parameters trained | 14.5 M of 41.3 M (35.1%) |

The rubric asks that one target pedestrian be tracked across a sequence without
being lost. Ground-truth person 35 is held by a single predicted ID for 94.8% of
the frames they appear in, before any detector fine-tuning. The median tells the
other half of the story: most people are not tracked well, and that is a
detection problem rather than a tracking one.

## Full sequence

| Metric | Value |
| --- | --- |
| MOTA | 0.232 |
| MOTP | 0.792 |
| True positives | 7,004 |
| False positives | 2,713 |
| False negatives | 10,829 |
| ID switches | 151 |
| Unique predicted IDs | 176 |

MOTP 0.792 means the boxes we do produce are tight. MOTA is dragged down almost
entirely by false negatives: the detector finds roughly 40% of the annotated
people.

## Ablation: does re-identification help?

Identical detector and thresholds, appearance weight set to zero.

| Metric | With Re-ID | Overlap only |
| --- | --- | --- |
| MOTA | 0.232 | 0.232 |
| MOTP | 0.792 | 0.792 |
| ID switches | 151 | 148 |
| Unique IDs | 176 | 176 |

**Re-identification currently changes nothing.** The explanation is below, and
it is worth presenting rather than hiding.

## Detection threshold sweep (150 frames)

| Threshold | MOTA | Recall | FP | FN | IDSW |
| --- | --- | --- | --- | --- | --- |
| 0.50 | -0.006 | 0.509 | 1,679 | 1,676 | 80 |
| 0.60 | 0.105 | 0.490 | 1,244 | 1,741 | 72 |
| 0.70 | 0.190 | 0.455 | 871 | 1,860 | 34 |
| 0.80 | **0.268** | 0.400 | 435 | 2,049 | 15 |

Recall barely moves: from 0.40 to 0.51 across the whole range, while false
positives quadruple. The people we miss are not low-confidence detections being
filtered out. They are people the COCO model does not find at all, which are the
small, distant and heavily occluded ones that a crowded street is full of.

---

## Why the ID fragmentation is not the problem it looks like

This is the part worth understanding properly, because the result is
counterintuitive.

### The symptom

The tracker produced **176 IDs for 54 real people**. On the face of it the
tracker is inventing people.

### There really was a bug

A test with a synthetic walking person, where the appearance embedding was held
**identical** throughout, showed the identity being lost after a short gap:

| Frames missed | IoU with the track's last known box | Result |
| --- | --- | --- |
| 2 | 0.538 | ID kept |
| 5 | 0.250 | **new ID** |
| 10 | 0.000 | **new ID** |

Two causes, both real:

1. **The track's box did not move.** When a detection was missed, the track kept
   the box from the last frame it was seen in, while the person kept walking. A
   second later the box was nowhere near them.
2. **Appearance was never consulted.** The tracker required boxes to overlap
   before it would even look at appearance. So a perfect appearance match was
   thrown away because the boxes had drifted apart, which is exactly the
   situation re-identification exists to handle.

So `max_age=30` was misleading. The track stayed in memory for 30 frames but
stopped being matchable after about 4.

### Fixing it made the tracking worse

| Configuration | IDs | MOTA | IDSW |
| --- | --- | --- | --- |
| **Original (what we ship)** | 176 | **0.232** | **151** |
| Motion prediction only | 206 | 0.233 | 153 |
| Motion + strict re-acquisition | 78 | 0.212 | 432 |
| Motion + re-acquisition | 54 | 0.212 | 421 |

Read the bottom row carefully. **54 IDs for 54 real people** looks like a perfect
result. It is not: ID switches almost tripled. The tracker is not giving each
person their own ID. It is handing the same small set of IDs around between
different people, like a baton.

### Why

A tracker can be wrong in two different ways, and they do not cost the same.

- **Splitting.** One person gets several IDs over time. You lose the thread, and
  you pick up a new one.
- **Merging.** One ID gets attached to several people. You do not lose the
  thread. You keep following it confidently, onto the wrong person, and now two
  people's trajectories are wrong instead of one being interrupted.

The fix made the tracker more willing to say *"you look like someone I lost,
welcome back."* That is the right instinct when you can trust two things: that
most people who disappear really do come back, and that you can reliably tell
people apart. Neither holds here.

- The detector finds about 40% of people. So most of the time a person
  "reappears", they are someone who was never tracked in the first place, not
  someone returning.
- The re-identification network is 93% accurate on pairs, not 100%. Across 600
  frames of a crowded street, 7% wrong is a lot of wrong.

Put together, an eager tracker spends most of its re-acquisitions merging
strangers. Splitting is ugly and cheap. Merging is tidy-looking and expensive.
At this recall, ugly and cheap wins.

### What we did

Both features are implemented and tested, and both are **off by default**
(`motion_prediction=False`, `reid_rescue_distance=0.0`), so the shipped
configuration reproduces the best measured result.

They are worth revisiting after the detector is fine-tuned. Re-acquisition needs
good candidates to choose between, and at 0.40 recall it does not have them.

### The lesson

**Unique ID count is a bad measure of tracking quality.** It was the number that
made the original look broken, and the number that made the broken version look
fixed. ID switches and MOTA both say the opposite.

---

## A number we had to withdraw

An earlier version of this document reported **97.2%** as the headline, taken
from the longest-lived predicted track as a fraction of the clip.

That number is not reproducible. Re-running an identical configuration produced
**73.0%**, while MOTA, MOTP, ID switches and unique ID count all reproduced
exactly. When tracks fragment, which fragment happens to be longest shifts
between runs, and the headline moves with it even though the tracking has not
changed.

It was also the wrong question. A long-lived track is not necessarily a
correctly tracked person; it could be one ID passed between several people.

`mot.eval.metrics.target_coverage` replaces it by anchoring to the ground truth:
for each real person, which single predicted ID covers the most of their frames.
That is the question the rubric asks, and it holds still across runs.

**Do not quote 97.2% anywhere.** The stable number is 94.8%.

---

## What to do next

1. **Fine-tune the detector.** Recall near 0.40 caps everything else.
2. **Re-measure the ablation afterwards.** The conclusion that re-identification
   does not help is a conclusion about this recall level, not a permanent one.
3. **Then re-test re-acquisition**, which is already implemented and disabled.

Details and ownership in [FINAL_GUIDE.md](FINAL_GUIDE.md).
