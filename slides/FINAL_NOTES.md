# Final presentation: speaker notes

About 15 minutes: 14:30 of talk including the video, then questions. Four
speakers, one laptop.

**How to use these notes.** This is what to say, written the way you'd say it.
Don't read it word for word. Learn the bold points and the numbers, and say
the rest in your own words. Every number here matches the slides, and the
slides are generated from our measured results. If anything ever disagrees,
**the slide is right**.

| # | Slide | Speaker | Time | Running |
| --- | --- | --- | --- | --- |
| – | Title | Ben | 0:15 | 0:15 |
| 1 | The task | Ben | 1:00 | 1:15 |
| 2 | System design | Ben | 1:00 | 2:15 |
| 3 | Detection: Faster R-CNN, fine-tuned | Ben | 1:00 | 3:15 |
| 4 | Data, splits, and honest evaluation | Geethika | 1:15 | 4:30 |
| 5 | Re-identification: a Siamese network | Tina | 0:45 | 5:15 |
| 6 | Challenge: the network learned the scene | Tina | 1:15 | 6:30 |
| 7 | Association: online, then offline | Ben | 1:00 | 7:30 |
| 8 | Challenge: the fix that made it worse | Ben | 1:00 | 8:30 |
| 9 | Challenge: the video showed what the metric hid | Ben | 1:15 | 9:45 |
| 10 | Results on held-out sequences | Sanjana | 1:00 | 10:45 |
| 11 | Every person, not just the best one | Sanjana | 0:30 | 11:15 |
| 12 | The video | Sanjana | 0:45 | 12:00 |
| – | Demo (21 s video, two pauses) | Sanjana | 0:45 | 12:45 |
| 13 | Self-evaluation | Sanjana | 1:15 | 14:00 |
| 14 | Summary, questions | Ben | 0:30 | 14:30 |

**If you're running long,** cut slide 11 and shorten slide 5 to two sentences.
Don't cut the demo or slides 6, 8 and 9. Those carry the result and the
judgement. **If you're running short,** slow down on slides 9 and 10; they
reward the extra time.

**Before the talk.** Copy these two files from `outputs/final/MOT16-08/` onto
the presenting laptop:

- `MOT16-08_target3_only.mp4`: the one you play. Only the target is drawn.
- `MOT16-08_target3_tracking.mp4`: the backup, with every other track in grey.
  Keep it open in case someone asks about the other people.

Don't use the files in `slides/figures/`. Those are the midterm clips.
Open the target-only video in VLC or QuickTime before you start, and don't
stream anything.

---

## Ben (0:00 to 3:15)

**Title.** Hi, we're Group 4. Our project is tracking a single pedestrian
through a MOT16 test video, and I'll start by explaining what that actually
asks of us.

**1. The task.** The task sounds simple. Pick one person in the video, put a
box on them in every frame they're in, and keep the same ID on them the whole
way through. What makes it hard is everything happening around them: people
cross in front of each other, the detector misses frames, and if you're not
careful the ID jumps to someone else. And a wrong ID is worse than a gap,
because it quietly tells you the wrong story about who went where.

At the midterm, on MOT16-02, our best person kept one ID for about 95% of
their frames, but the median person only for about 22%. So the goal for the
final was clear: one target, every frame, one ID, and without cheating our
way there.

**2. System design.** The pipeline has four stages. Faster R-CNN finds the
people. A Siamese network turns each person crop into an appearance vector.
An online tracker links detections frame to frame. And the new part is an
offline stage at the end that repairs broken tracks once the whole video has
been seen.

Two design decisions shaped everything else. First, we run the networks once
per sequence and cache their output, so every tracker experiment runs in
seconds on a laptop. That's what let us try hundreds of configurations.
Second, the course frames this as video analysis, not live tracking. The
whole clip exists before we answer, so we can use hindsight to fix identity.

**3. Detection.** The detector is Faster R-CNN with a ResNet-50 and FPN
backbone, pretrained on COCO. The FPN matters here because a lot of
pedestrians are small and far away. Following the assignment's few-shot
setup, we froze the backbone and trained only the region proposal network
and the box head. That's 14.5 million of the 41 million parameters, trained
on 3,291 frames from four sequences for four epochs. One detail that helped:
the new two-class head starts from COCO's own person classifier, so training
begins from a detector that already works.

*Point at the table.* On sequences we never trained on, precision went from
0.78 to 0.86, but recall barely moved, from 0.60 to 0.62. So it got more
precise, but it still misses small, hidden people, and that limit comes back
later.

Geethika will take you through the data.

## Geethika (3:15 to 4:30)

**4. Data and splits.** MOT16 has seven training sequences with ground truth
and seven test sequences without. We split the training set three ways. Four
sequences, 04, 05, 10 and 13, train the detector and the Re-ID network.
Three, 02, 09 and 11, are held out from all training, and every number in
this talk is measured on those three. The test sequence is only used for the
video, and nothing is fitted on it.

For augmentation, the detector sees horizontal flips and colour jitter. The
Re-ID crops also get random cropping and random erasing, which mimics a
person being partly blocked. We don't flip vertically, because pedestrians
are always upright. The annotation traps from the midterm still apply: boxes
are 1-indexed, and some classes look like people but aren't scored.

*Point at the box.* We also found a bug this round. The Re-ID sampler used a
single random generator, and PyTorch copies it into every data-loader worker.
So with two workers, every training pair was drawn twice, and the midterm
model saw half the data we thought it did. It's fixed, and there's a test
that fails on the old code.

Tina's going to talk about re-identification.

## Tina (4:30 to 6:30)

**5. Siamese network.** Re-identification answers one question: are these
two crops the same person? A classifier can't do that here, because new
people keep walking into the scene. So instead we learn a similarity. One
network is applied to both crops, each crop becomes a 128-dimensional unit
vector, and a contrastive loss pulls matching pairs together and pushes
everyone else apart. For the final version we used an ImageNet-pretrained
ResNet-18 with its last stride removed, so it keeps more spatial detail. The
midterm's small CNN is our baseline.

**6. The network learned the scene.** This was our most instructive failure.
As we trained, pair accuracy went up, but retrieval on new people went
*down*, below an untrained network. *Point at the random-pairs rows.* The
reason is the training pairs. A positive pair is two crops from the same
track, so it's always the same street. A random negative usually comes from a
different video, so a different street. The network learned to recognise
streets. That passes the pair test, but it's useless for tracking, where
everyone in the frame is on the same street.

We'd also been measuring it wrong. Two crops a frame apart are almost
identical, and an untrained network scored 0.97 rank-1 just by finding those
near-duplicates. We exclude them now.

The fix was to build every training batch from 16 people in one scene and use
every pair in the batch, plus Market-1501 for people seen from different
cameras. *Point at the last row.* That's the only version that clearly beats
an untrained network, mostly in mAP. It's still the weakest part of the
system, and we say so.

Back to Ben for the tracker.

## Ben (6:30 to 9:45)

**7. Association.** Online, frame by frame, the tracker is deliberately
cautious. A Kalman filter predicts where each track should be. The Hungarian
algorithm matches detections to tracks using half overlap, half appearance.
But a match only counts if the boxes overlap by at least 0.6 *and* the
appearances agree, and a lost track stays matchable for just five frames.

Anything harder is left to the offline step, once the whole video is in.
There, we join a track that ends to one that starts up to 60 frames later,
but only if three things agree: appearance, predicted position, and size. We
fill short gaps of up to 40 frames by interpolation, and those boxes are
drawn dashed. All of these thresholds came from a search over 288
configurations on the held-out sequences.

**8. The fix that made it worse.** Why so cautious online? Because of the
midterm. On MOT16-02 we had 176 IDs for 54 people, and there was a real bug:
when a track lost its person, the box froze while they kept walking. We fixed
it, and got exactly 54 IDs, which looked perfect. But ID switches went from
151 to 421. The tracker was handing IDs from one stranger to another. The
lesson: splitting one person into two IDs is cheap, but merging two people
under one ID is expensive. So the risky question, "is this the person I
lost?", now gets answered offline, with both sides of the gap in view.

**9. The video showed what the metric hid.** This is the challenge I'd most
like you to remember. Our first version of the final tracker improved IDF1,
so we rendered the test video and checked it frame by frame. The first target
our selection rule picked walked into shade where we couldn't verify the box.
The second turned out to be three different people under one ID. The metric
hadn't told us that.

So we built two measures for exactly that failure: tracks that end up on two
people, and every stitch checked against ground truth. They pointed at the
*online* tracker. With the midterm settings, 40 of 133 long tracks were
shared between people, because a lost track stayed matchable for 30 frames
and grabbed whoever walked into it. The Kalman filter brought that to 33,
and the tight gates on the last slide brought it down to 9. We also tried
ByteTrack's low-score pass, which is a published improvement, and with our
detector it made MOTA worse, so it's off.

Sanjana will show the results.

## Sanjana (9:45 to 14:00)

**10. Results.** This table adds one change per row, all on the held-out
sequences, averaged over the three. IDF1 is the metric to watch: it measures
how often a box carries the right person's identity. Compared with the
midterm system, IDF1 goes from 0.46 to 0.63, MOTA from 0.44 to 0.55, and the
number of people we hold for at least 90% of their time goes from 7 to 20,
out of 94. *Point at the last column.* The tight gates drive the shared
tracks down, and stitching pushes some back up. That's the price of
stitching.

One caveat. We chose our settings on these same three sequences, so we also
cross-validated: tune on two, test on the third. That gives IDF1 0.61, which
is the fairer number, and it's still well above the midterm.

**11. Every person.** Each column here is one person. Orange is the midterm
system, blue is the final one. The improvement is spread across many people,
not one lucky track. A few people are held almost the whole way. On each
sequence, our best person keeps one ID for all but three of their frames.
But most people are held for only part of their time on screen.

**12. The video.** For the video we used MOT16-08, a test sequence: a static
street camera with people crossing all the time. We fixed the rule before
looking: take the longest track that goes through an occlusion, and keep it
only if every frame passes inspection. Target 3 passed. It has one ID in all
625 frames, and every frame where they're visible shows the same person. The
target is blocked twice, and both times the offline step rejoins the track.
36 boxes are interpolated and drawn dashed. We checked how much to trust
those: on held-out data, 56% land on the hidden person, and 85% on the scene
most like this one.

**Demo.** *Switch to `MOT16-08_target3_only.mp4`. Play it through once
without talking, 21 seconds. Then go back and pause twice.*

- *At about 0:02 (frame 59):* "Here a man walks right in front of them. The
  dashed box is our estimate of where they are while they're hidden."
- *At about 0:14 to 0:15 (frames 430 to 450):* "And here a woman passes in
  front. They're mostly hidden, so the box is dashed again, and the ID
  survives."

*The strip on slide 12 shows these same two moments if the video won't play.*

**13. Self-evaluation.** On speed: on an A100, detection takes 53
milliseconds a frame, Re-ID 26, and the tracker about 2, so about 12 frames
per second end to end. On a laptop CPU, detection alone takes almost three
seconds a frame. It's offline by design anyway, since the stitching needs the
whole video.

What works: the target is held with one ID for the whole test video, and
Re-ID finally matters. Without it, IDF1 drops to about 0.5.

Now the limitations. About 7 in 10 of the stitches we can check are correct,
so merged identities still happen. A stricter ambiguity rule gets that to 8
in 10, but it costs IDF1, so we left it off. Re-ID rank-1 is only 0.42.
Recall still caps crowded scenes: 0.48 on MOT16-02. We tuned on the
sequences we report, which is why we quote the cross-validated 0.61. Flipping
images at test time improved retrieval but not tracking, so it's off. And the
test target is checked by eye, because the test set has no ground truth.

Ben's going to wrap up.

## Ben (14:00 to 14:30)

**14. Summary.** So, to recap: a fine-tuned detector, a Siamese ResNet-18, a
cautious Kalman and Hungarian tracker, and an offline step that repairs
identity with hindsight. On the test video the target keeps one ID in every
frame. And honestly, the thing that moved us forward most was measuring the
right failure. A rising metric was hiding merged identities, and a rising
accuracy was hiding a network that had learned backgrounds. Thanks, and we're
happy to take questions.

---

## Likely questions

Whoever owns the topic answers. If you're not sure, say so and hand it on.

**Does an interpolated box really count as tracking the target? (Sanjana)**
The task asks for a box on the target in every frame. In 589 of the 625
frames the box is a real detection. In the other 36, the target is hidden or
mostly hidden behind someone, or right at the edge of the frame, so there's
nothing to detect, and the box is our estimate. It's drawn dashed and
labelled on screen, we count it in the report, and we measured how good these
estimates are: 56% on held-out data, 85% on the most similar scene. The ID is
kept through two offline re-links, and we show both on slide 12.

**How did you choose the target? Isn't that cherry-picking? (Sanjana)**
We fixed the rule before looking: the longest track through an occlusion,
accepted only if every frame passes. To be fully transparent, an earlier
version of our tracker failed that rule twice, and that's what led to the
tight gates. So the test video did shape the design, even though no
parameter was fitted on it. And our quantitative claims are on 94 held-out
people, not on this one target.

**Why MOT16-08? (Sanjana)**
It's typical of the test set: a static street-level camera with normal
density and lots of crossing. MOT16-01 is sparse, which would be too easy.
MOT16-03 is a dense overhead crowd and MOT16-14 is filmed from a moving tram,
which would be the hardest. It also resembles MOT16-09, one of our held-out
sequences, so we have measured numbers for a similar scene.

**How do your numbers compare to the MOT16 leaderboard? (Sanjana)**
They don't directly. The leaderboard scores the test set through the
benchmark server. Our numbers are on held-out training sequences, with our
own detector, averaged per sequence, and we never submitted to the server.
The comparison we can make honestly is against our own midterm system under
the same protocol.

**How much came from the detector and how much from the tracker? (Ben)**
With the midterm tracker, the better detector and Re-ID lift MOTA from 0.44
to about 0.52, but IDF1 only moves from 0.46 to 0.48. The jump to 0.63 comes
from the tracker and the offline step. Going the other way, putting the COCO
detector back into the final system gives IDF1 0.60 and MOTA 0.47.

**Why did you tune on the sequences you report on? (Ben)**
MOT16 only has seven sequences with ground truth, and we needed four of them
to train on. A separate tuning set would have left us one sequence to report
on. So we cross-validated instead: tune on two, test on the third. That gives
IDF1 0.61 rather than 0.63, and we report both.

**Why didn't ByteTrack's low-score pass help? (Ben)**
The extra low-confidence boxes added more false positives and ID switches
than the occluded people they recovered. It's implemented and tested, just
switched off.

**Why freeze the backbone? (Ben)**
That's the assignment's few-shot setup, and it keeps training cheap. If we
had more time, unfreezing it is the first thing we'd try for recall.

**Why not YOLO? (Ben)**
Offline tracking cares more about finding small, half-hidden people than
about frame rate. The assignment is also built around Faster R-CNN.

**What augmentation did you use? (Geethika)**
For the detector, horizontal flips and colour jitter. For the Re-ID crops,
random cropping, flips, colour jitter, and random erasing to mimic occlusion.
No vertical flips or big rotations, since pedestrians are always upright.

**Why is Re-ID so weak? (Tina)**
Everyone in a frame shares the same background and lighting, the crops are
small, and four training sequences only give a few hundred identities.
Market-1501 helped the most. In the tracker it mostly vetoes wrong matches,
and motion and size do a lot of the linking.

**Why did flipping at test time not help? (Tina)**
It improved retrieval, rank-1 from 0.42 to 0.46, but tracking IDF1 dropped
to about 0.61. Better retrieval on its own didn't turn into better tracking,
so we left it off.

**Why a Kalman filter instead of the midterm's motion model? (Ben)**
The midterm model just extrapolated a velocity, with no sense of how
uncertain it was. The Kalman filter tracks its own uncertainty, which is what SORT
uses, and its noise scales with box size, the way Deep SORT does it.

**How do you know your metrics are right? (Sanjana)**
We use py-motmetrics, the standard implementation, with the benchmark's
handling of non-scored people. Every number in the report is generated
from our saved results, and a test fails if the report drifts from the data.

**Who did what? (anyone)**
Each of us owned one module, and that's the part each of us presented: Ben
did detection and tracking, Geethika the data pipeline, Tina
re-identification, and Sanjana evaluation and visualisation.

**What would you do with more time? (Ben)**
A stronger Re-ID model trained on more identities, fine-tuning the full
detector for recall, and a smarter interpolation for moving cameras.

**Could this run in real time? (Ben)**
Not as designed, because the offline step needs the whole video. The online
part could; on a GPU the detector is the bottleneck.
