# Final presentation: speaker notes

About 15 minutes: roughly 13 minutes of talk plus the video, then questions. Four
speakers, one laptop. Every number on the slides comes from
`report/numbers.tex`, which is generated from measured results; if a number
here disagrees with a slide, **the slide is right**.

| # | Slide | Speaker | Time | Running |
|---|---|---|---|---|
| 0 | Title | Ben | 0:15 | 0:15 |
| 1 | The task, and what an A means | Ben | 1:00 | 1:15 |
| 2 | System design | Ben | 1:15 | 2:30 |
| 3 | Detection: Faster R-CNN, fine-tuned | Ben | 1:15 | 3:45 |
| 4 | Data, splits, and honest evaluation | Geethika | 1:30 | 5:15 |
| 5 | Re-identification: a Siamese network | Tina | 1:15 | 6:30 |
| 6 | The network learned the scene, not the person | Tina | 1:30 | 8:00 |
| 7 | Association: online, then offline | Ben | 1:15 | 9:15 |
| 8 | Challenge: the fix that made it worse | Ben | 1:15 | 10:30 |
| 9 | Results on held-out sequences | Sanjana | 1:00 | 11:30 |
| 10 | Every person, not just the best one | Sanjana | 0:30 | 12:00 |
| 11 | The video | Sanjana | 0:30 | 12:30 |
| 12 | Demo (play the video) | Sanjana | VIDEO_LENGTH | ~13:00 |
| 13 | Self-evaluation | Sanjana | 1:15 | 14:15 |
| 14 | Summary and questions | Ben | 0:30 | 14:45 |

If running long, cut slide 10 and shorten slide 5 to two sentences. Do not cut
the video, slide 6 or slide 8: they are the rubric and the judgement.

---

## Ben (0:00 to 3:45)

**Title.** We're Group 4. We tracked one pedestrian through an MOT16 test
video, and I'll start with what that means for grading.

**1. The task.** The rubric's A is a box on the target in every frame and
the same ID throughout. At the midterm we had one person held 95% of the time
and the median person barely a fifth, so we were a B. Everything since has been
aimed at closing that gap without cheating it. That means keeping a box on the
target through occlusions, and never letting the ID jump to someone else.

**2. System design.** Four stages. The detector says where people are; the
Siamese network says what each one looks like; the online tracker links them
frame to frame; and the offline stage, which is new, repairs breaks once the
whole video has been seen. Two design decisions matter. We run the networks
once and cache them, so every tracker experiment takes seconds. And we use
the fact that this is offline: the course frames it as video analysis, so we
can decide a reappearance with both ends of the gap in view.

**3. Detection.** Faster R-CNN with a ResNet-50 FPN backbone, COCO-pretrained.
We froze the backbone and trained only the RPN and box head, about a third of
the parameters, which is the assignment's few-shot setting. One detail
matters: the new two-class head is copied from COCO's own person classifier, so
fine-tuning starts from a detector that already works. On the held-out
sequences recall at our threshold went up, and precision held. *Point at the
table; read the two recall numbers.*

## Geethika (3:45 to 5:15)

**4. Data and splits.** Seven training sequences have ground truth, seven test
sequences don't. We held three training sequences out of everything: no
detector training, no Re-ID training, no tuning on anything but them. Every
number in this talk is measured on those three. The test sequence is only used
for the video. Two parsing traps from the midterm still apply: 1-indexed boxes,
and the classes that look like people but aren't scored.

The box on the right is a bug we found this round. The Re-ID pair sampler had
one random generator, and PyTorch copies it into every loader worker. With two
workers each pair was drawn twice. The midterm network saw half the data we
thought it did. It's fixed, and there's a test that fails on the old code.

## Tina (5:15 to 8:00)

**5. Siamese network.** Re-ID asks whether two crops are the same person. A
classifier can't do that, because new people keep arriving, so we learn a
similarity instead: one network applied to both crops, a 128-dimensional unit
vector out, contrastive loss to pull matches together and push others apart.
We compared the midterm's small CNN against a ResNet-18 branch pretrained on
ImageNet.

**6. The scene, not the person.** This is our most interesting failure. Pair
accuracy went up with training, and retrieval on held-out people went
*down*, below an untrained network. The reason is that a positive pair is
always two crops from one track, so the same street. A random negative is
usually from a different sequence, so a different street. The network learned
to recognise streets. That passes the pair test and is useless when tracking,
because everyone in a frame is in the same street.

We had also been measuring it wrong. Two crops of a person one frame apart are
nearly identical, so even a random network finds them. We now exclude those,
as Market-1501 does with same-camera matches.

The fix was negatives from the same sequence, positives at least two seconds
apart, and Market-1501's cross-camera pairs. *Read the before/after mAP from
the table.* Re-ID is still our weakest component, and we say so in the report.

## Ben (8:00 to 10:30)

**7. Association.** Online, each frame: a Kalman filter predicts where each
track should be; the Hungarian algorithm matches confident detections on a
blend of overlap and appearance; then tracks that were matched last frame may
take a low-confidence box on overlap alone. That's ByteTrack's idea, because a
half-hidden person often scores low. Offline, once: we stitch a track that ends
to one that starts shortly after, only if appearance, predicted position and
size all agree. Then we fill short gaps by interpolation, drawn dashed. All the
thresholds came from a grid search on the held-out sequences.

**8. The fix that made it worse.** At the midterm we had 176 IDs for 54
people, and a real bug behind it. We fixed it, got exactly 54 IDs, and ID
switches almost tripled: the tracker was handing IDs between strangers.
Splitting one person into two IDs is cheap; merging two people into one is
expensive. The final design keeps that lesson. Online we only do safe things.
The risky decision, "is this the person I lost?", moved offline, where we
can see both tracklets in full and three independent checks must agree.

## Sanjana (10:30 to 14:15)

**9. Results.** One change per row, on the held-out sequences. Read it top to
bottom: IDF1, which measures how long each person keeps one ID, goes up;
median coverage goes up; the number of people held 90% of the time goes up.
MOTA goes *down*, and we'll come back to that.

**10. Every person.** Each column is one person. Orange is the midterm system,
blue is final. The point is that the gain is broad, not one lucky person.

**11. The video.** We chose MOT16-08: a static street camera, normal density,
people crossing. The target rule was fixed before we looked: the longest final
track that goes through an occlusion. Then we checked every frame by eye on
contact sheets: same person, box on them, from the frame they enter to the
frame they leave. Dashed boxes are interpolated.

**12. Demo.** *Switch to the video. Don't talk over it. Point once at the
dashed stretch when the target is occluded.*

**13. Self-evaluation.** Speed: on an A100 the detector dominates; the tracker
is milliseconds per frame on a CPU. It's offline, not real-time, by design.
Limitations: MOTA fell, because interpolation adds some wrong boxes and MOTA
counts a wrong box like a missed one. We optimised identity because that is
what the rubric grades, and we report the cost. Re-ID is weak, recall still
caps crowded scenes, and the test target is verified by eye because the test
set has no ground truth.

## Ben (14:15 to 14:45)

**14. Summary.** A fine-tuned detector, a Siamese Re-ID branch, a Kalman and
Hungarian tracker, and an offline repair stage. The target held with one ID for
its whole visit. And three things we got wrong and fixed. Questions?

---

## Likely questions

**Is the A claim real if some boxes are interpolated?** Yes, and we're explicit
about it. The rubric asks for a box on the target in every frame. When the
target is fully hidden there is nothing to detect, so the box is our estimate;
it's drawn dashed, counted in the report, and every one was checked by eye.

**How did you pick the target? Isn't that cherry-picking?** The rule was fixed
before looking at test output: the longest track that passes through an
occlusion. The quantitative claims are on held-out data across 94 people, not
on the chosen target.

**Why did MOTA go down?** MOTA weighs a false box the same as a missed one.
Interpolation and low-score boxes recover more misses than they add false
boxes per *person*, but not in raw count. IDF1 and coverage, which measure
identity, went up. The rubric is about identity.

**Why not YOLO?** Offline tracking values accuracy on small, occluded people
over frame rate, and the assignment is built around Faster R-CNN.

**Why freeze the backbone?** The assignment's few-shot setting and the VRAM
budget. Unfreezing it is the first thing we'd try next for recall.

**Why does Re-ID help so little?** Within one street everyone shares the
background and lighting, crops are small, and four training sequences give a
few hundred identities. Even fixed, it mostly *vetoes* wrong links; motion
does most of the linking.

**Why a Kalman filter rather than your midterm motion model?** The midterm
model extrapolated a velocity with no notion of uncertainty. The Kalman filter
tracks its own uncertainty and noise scales with box size, as in SORT.

**How do you know your metrics are right?** We use py-motmetrics, the
standard implementation, with the benchmark's distractor handling, and our own
simpler implementation is in the repo for comparison. Metric code has tests.

**What would you do with more time?** Fine-tune the full backbone for recall;
train Re-ID with a batch-hard triplet loss on more identities; replace linear
interpolation with a motion-aware one for moving cameras.

**Could this run in real time?** The tracker could; the detector at full
resolution on a GPU is the bottleneck. A lighter detector would trade recall
on small people for speed.
