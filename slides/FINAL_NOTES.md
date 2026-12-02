# Final presentation: speaker notes

About 15 minutes: 14:15 of talk including the 21-second video, then questions.
Four speakers, one laptop. Every number on the slides comes from
`report/numbers.tex`, generated from measured results. If a number spoken here
ever disagrees with a slide, **the slide is right**.

| # | Slide | Speaker | Time | Running |
| --- | --- | --- | --- | --- |
| – | Title | Ben | 0:15 | 0:15 |
| 1 | The task, and what an A means | Ben | 1:00 | 1:15 |
| 2 | System design | Ben | 1:00 | 2:15 |
| 3 | Detection: Faster R-CNN, fine-tuned | Ben | 1:00 | 3:15 |
| 4 | Data, splits, and honest evaluation | Geethika | 1:15 | 4:30 |
| 5 | Re-identification: a Siamese network | Tina | 1:00 | 5:30 |
| 6 | Challenge: the network learned the scene | Tina | 1:30 | 7:00 |
| 7 | Association: online, then offline | Ben | 1:00 | 8:00 |
| 8 | Challenge: the fix that made it worse | Ben | 1:00 | 9:00 |
| 9 | Challenge: the video showed what the metric hid | Ben | 1:15 | 10:15 |
| 10 | Results on held-out sequences | Sanjana | 1:00 | 11:15 |
| 11 | Every person, not just the best one | Sanjana | 0:30 | 11:45 |
| 12 | The video | Sanjana | 0:30 | 12:15 |
| – | Demo: play `MOT16-08_target3_only.mp4` (21 s) | Sanjana | 0:30 | 12:45 |
| 13 | Self-evaluation | Sanjana | 1:00 | 13:45 |
| 14 | Summary, questions | Ben | 0:30 | 14:15 |

**If running long,** cut slide 11 and shorten slide 5 to two sentences. Do not
cut the demo or slides 6, 8 and 9: they are the rubric and the judgement.

**Before the talk:** copy both video files onto the presenting laptop. Play the
target-only one; keep the all-tracks one for questions. Do not
stream it. Beamer cannot embed video reliably, so open it in VLC or QuickTime
beforehand and switch to it at the Demo slide.

---

## Ben (0:00 to 3:15)

**Title.** We're Group 4. We tracked one pedestrian through an MOT16 test
video, and I'll start with what that means for grading.

**1. The task.** An A is a box on the target in every frame and the same ID
throughout. At the midterm our best person was held 95% of the time but the
median person barely a fifth, so we were a B. Everything since has aimed at
closing that gap without cheating it: keeping a box on the target through
occlusions, and never letting the ID jump to someone else.

**2. System design.** Four stages. The detector says where people are, the
Siamese network says what each looks like, the online tracker links them
frame to frame, and the offline stage, which is new, repairs breaks once the
whole video has been seen. Two decisions matter. We run the networks once and
cache their output, so every tracker experiment takes seconds. And we use the
fact that this is offline: we can decide "is this the person I lost?" with
both ends of the gap in view.

**3. Detection.** Faster R-CNN, ResNet-50 with FPN, COCO-pretrained. We froze
the backbone and trained the RPN and box head, about a third of the
parameters, the assignment's few-shot setting. The new two-class head is
copied from COCO's own person classifier, so fine-tuning starts from a working
detector. *Point at the table.* Honestly: it became more precise, but recall
barely moved. It still misses small, hidden people, and that caps crowded
scenes.

## Geethika (3:15 to 4:30)

**4. Data and splits.** Seven training sequences have ground truth, seven
test sequences don't. We held three training sequences out of everything: no
detector training, no Re-ID training. Every number in this talk is measured on
those three. The test sequence is used only for the video, and nothing is
fitted on it. The parsing traps from the midterm still apply: 1-indexed boxes,
and classes that look like people but aren't scored.

The box on the right is a bug we found this round. The Re-ID sampler had one
random generator, and PyTorch copies it into every data-loader worker, so with
two workers every pair was drawn twice. The midterm network saw half the data
we thought it did. It's fixed, with a test that fails on the old code.

## Tina (4:30 to 7:00)

**5. Siamese network.** Re-ID asks whether two crops are the same person. A
classifier can't do that, because new people keep arriving, so we learn a
similarity: one network applied to both crops, a 128-dimensional unit vector
out, and a contrastive loss that pulls matches together and pushes others
apart. The final branch is an ImageNet ResNet-18 with its last stride removed
so it keeps more spatial detail; the midterm's small CNN is the baseline.

**6. The scene, not the person.** Our most instructive failure. Pair accuracy
went up with training, and retrieval on held-out people went *down*, below an
untrained network. A positive pair is two crops from one track, so the same
street; a random negative is usually from a different video, so a different
street. The network learned streets. That passes the pair test and is useless
for tracking, where everyone shares the street.

We'd also been measuring it wrong: two crops of a person one frame apart are
nearly identical, and an untrained network scored 0.97 rank-1 by finding them.
We now exclude those.

The fix: every training batch is 16 people from *one* scene, every pair in it
counts, and Market-1501 adds cross-camera identities. *Point at the last row.*
It clearly beats an untrained network in mAP; rank-1 is only modestly better.
Re-ID is still our weakest component, and we say so.

## Ben (7:00 to 10:15)

**7. Association.** Online, each frame, we're deliberately conservative: the
Kalman filter predicts each track, the Hungarian algorithm matches on overlap
plus appearance, and a match is allowed only if the boxes overlap by 0.6
*and* the appearance agrees. A lost track stays matchable for five frames,
no longer. Offline, once: we stitch a track that ends to one that starts
shortly after, only if appearance, predicted position and size all agree, then
fill short gaps by interpolation, drawn dashed. The thresholds came from a
grid search of 288 configurations on the held-out sequences.

**8. The fix that made it worse.** At the midterm: 176 IDs for 54 people, and a
real bug behind it. We fixed it, got exactly 54 IDs, and ID switches almost
tripled: the tracker was passing IDs between strangers. Splitting one person
is cheap; merging two is expensive. So the risky decision moved offline,
where both tracklets are complete and three checks must agree.

**9. The video showed what the metric hid.** This is the challenge I'd most
like you to remember. Our first version of the final tracker raised IDF1, so
we rendered the test video and checked it frame by frame. Our selection rule's
first target walked into shade where we couldn't verify the box. The second
was three different people under one ID. IDF1 hadn't told us. So we built two
measures for exactly this: tracks shared between two people, and every stitch
checked against ground truth. They pointed at the *online* tracker: a lost
track's prediction drifted for 30 frames and grabbed whoever it landed on. The
tight gates on the previous slide cut shared tracks from 40 to 9. We also
tried ByteTrack's low-score pass; with our detector it made things worse, so
it's off.

## Sanjana (10:15 to 13:45)

**10. Results.** One change per row, on the held-out sequences. Compared with
the midterm system, IDF1, which measures how long each person keeps one ID,
goes from 0.46 to 0.63, MOTA from 0.44 to 0.55, and the number of people held
90% of the time from 7 to 20. We tuned on these same sequences, so we also
cross-validated: tuned on two, scored on the third, IDF1 is 0.61. That's the
fair number, and it's still far above the midterm. Notice the "Shared" column: the tight gates
drive it down, stitching pushes it back up. That's the price of stitching.

**11. Every person.** Each column is one person; orange is the midterm system,
blue is final. The gain is broad, not one lucky person. A few people are near
100%; most are not, which is why we'd call this A for some people and B for
most.

**12. The video.** MOT16-08: a static street camera, normal density, people
crossing. The rule was fixed before we looked: the longest final track that
goes through an occlusion, accepted only if every frame passes inspection. We
checked all 625 crops on contact sheets. Same person, same ID, every frame.
Dashed boxes are where they're hidden and the box is interpolated. Can you
trust a dashed box? On held-out data with ground truth, 56% land on the hidden
person, and 85% on the scene most like this one.

**Demo.** *Switch to the video. Don't talk over it. Point once at each dashed
stretch: around 2 seconds in and around 14 seconds in.*

**13. Self-evaluation.** Speed: on an A100 the whole pipeline runs at 12
frames per second, and the tracker itself takes 2 milliseconds a frame on a
CPU. It's offline by design. Limitations, plainly: about 7 in 10 stitches we
can check are correct, so merges remain. A stricter "ambiguity" rule gets that
to 8 in 10 but loses identity elsewhere, so it's off. Flip augmentation
improved Re-ID retrieval but not tracking, so it's off too. Re-ID is weak. Recall still caps
crowded scenes. We tuned on the same sequences we report on. And the test
target is verified by eye, because the test set has no ground truth.

## Ben (13:45 to 14:15)

**14. Summary.** A fine-tuned detector, a Siamese ResNet-18, a cautious Kalman
and Hungarian tracker, and an offline repair stage; the target held with one
ID for the whole test video. What actually moved us forward was measuring the
right failure: a rising metric hid merged identities, and a rising accuracy
hid a network that had learned backgrounds. Questions?

---

## Likely questions

**Is it really an A if some boxes are interpolated?** The rubric asks for a box
on the target in every frame without missing them. When the target is fully
hidden there is nothing to detect, so the box is our estimate. It's drawn
dashed, labelled on screen, counted in the report (36 of 625), and we measured
how good such estimates are: on held-out data, 56% overall and 85% on the most
similar scene land on the hidden person.

**Why show only the target in the video?** The assignment asks for a video of a
single target. The all-tracks version of the same run is there too, and the
report measures every person, not just this one.

**How did you choose the target? Isn't that cherry-picking?** The rule was
fixed before looking: the longest track through an occlusion, accepted only if
every frame passes. And to be transparent: under an earlier tracker
configuration that rule's first two candidates *failed* inspection. That
failure is what led to the tight gates. Because of that, the test video did
influence our design, even though no parameter was fitted on it. The
quantitative claims are on 94 held-out people, not on the chosen target.

**Why did you tune on the sequences you report on?** MOT16 has only seven
sequences with ground truth and we needed four to train on. So we
cross-validated: choose on two, score on the third. That gives IDF1 0.61
instead of 0.63; we report both.

**Why did ByteTrack's low-score pass not help?** The extra low-confidence boxes
added more false positives and ID switches than the occluded people they
recovered. It's implemented and tested, just disabled.

**Why is Re-ID so weak?** Everyone in a frame shares background and lighting,
crops are small, and four training sequences give a few hundred identities.
Market-1501 helped most. In our tracker it mostly vetoes wrong matches;
motion and size do much of the linking.

**Why not YOLO?** Offline tracking values accuracy on small, occluded people
over frame rate, and the assignment is built around Faster R-CNN.

**Why freeze the backbone?** The assignment's few-shot setting. Unfreezing it
is the first thing we'd try for recall.

**How do you know your metrics are right?** We use py-motmetrics, the standard
implementation, with the benchmark's distractor handling. Our own simpler
CLEAR-MOT code is kept for comparison, and a test fails if the report's
numbers drift from the data.

**What would you do with more time?** Train the Re-ID with more identities and
a stronger loss, fine-tune the full detector for recall, and replace linear
interpolation with a motion-aware one for moving cameras.

**Could it run in real time?** Not as designed: stitching needs the whole
sequence. The online part could; on a GPU the detector is the bottleneck.
