# RexJaw upgrade experiment: build plan and record

**Merged into RexJaw on 19 December 2026.** This folder is the record: the plan, the benchmark
with all its results, the probes, the dashboard (`open_dashboard.bat`) and the step that was left
out. The ten build commits are in the main history. Where the text below says `experiment/`, read
this folder; `experiment/build` is now RexJaw itself. The benchmark still runs:
`.venv\Scripts\python docs\upgrade_2026-12\bench\bench.py` (it needs the shots on drive E:).
Scripts in `bench/probes` are kept as they were used and may need their paths changed.

Started 17 December 2026. Goal: solve hard shots (motion blur, fast pans, rolling
shutter, zooms) from the plate alone, better than the working build and better than
3DEqualizer, and let the artist feel the difference before anything is merged.

## Rules

1. **The working build is not touched.** All work happens in `experiment/build`, a full
   private copy of the app made on 17 December 2026. The dashboard compares the working
   `rexjaw` folder with its fingerprint from that day and shows an alarm if a file changed.
2. **No AI.** No neural networks, no trained models, no model downloads. Only classical
   image matching, geometry and optimisation. AI has a plan of its own, later.
3. **Every gain is measured.** A phase is finished when its gate below is met on the
   benchmark, not when the code is written. A result that gets worse is shown too.
4. **Nothing is merged without the artist's go** after trying the experimental app.

## Where things are

| Path | What |
| --- | --- |
| `experiment/PLAN.md` | this plan |
| `experiment/build/` | the experimental app (own small git history, ignored by the main repository) |
| `experiment/bench/` | the benchmark scripts |
| `experiment/dashboard/` | the live page; start it with `experiment/open_dashboard.bat` |
| `experiment/state/` | what the page shows: phases, results, log |
| `experiment/run_experiment.bat` | starts the experimental app with its own settings folder |

## Benchmark

Six computer-made shots with a known true camera (`E:\QC_3DE_vs_RexJaw\shots`, only read,
never written). Each shot is tracked **from the plate alone** from the same 144 seeds, with
no hand clean-up, then solved. Two numbers count:

- **Tracks off**: how many of the 144 tracks end up on the wrong feature (2 px or more from the truth).
- **Camera error**: median distance between the solved and the true camera, in cm.

3DE's numbers are for *perfect* tracks, because its tracker was never measured. The target
is to match that from the plate alone, which is harder.

The shots are computer-made. A win on them is not yet a win on real footage: phase 7 needs real shots.

## Phases

### Phase 0: safe copy, dashboard, test bench
Copy of the app, fingerprint of the working build, live page, benchmark that runs from one command.
**Gate:** the benchmark reproduces the numbers measured on 17 December.

### Phase 1: the three known faults
- Point Finetuning respects rolling shutter and no longer spoils good points.
- Distant points (under 1 degree of parallax) stay in the solve and are marked "weak depth".
- Every point that is dropped or weak is named in the message and can be selected.

**Gate:** rolling shutter shot with perfect tracks under 0.5 cm with default settings (was 19.9 cm);
no distant point lost; all other shots no worse.

### Phase 2: the new tracker
- *Picture motion first*: measure how the whole picture moved between two frames, start each search there.
- *Blur matching*: blur the reference pattern the way the frame is blurred, then compare.
- *Several candidates*: keep the best few places per frame and choose the best path through all frames.
- *There-and-back check*: a position counts only if tracking back returns to the start.
- *Slip test*: stop on the frame where a track leaves its feature, instead of carrying on.

**Gate:** at most 10 of 144 tracks off on every shot (was 113 and 125 on the two hard ones).

### Phase 3: solve-guided tracking and automatic clean-up
- A quick solve from the sure tracks predicts where every point must be; lost points are found again there.
- Tracks that do not fit one camera move are cut or weighted down.
- Track, solve, clean, track again, until nothing improves.

**Gate:** camera error from the plate alone at or under 3DE's number with perfect tracks on
the dolly, blur, rolling shutter and focus shots.

### Phase 4: rolling shutter and zoom
- Rolling shutter from the true camera path between frames, not a straight-line guess.
- Zoom: several start curves, smoothness, distant points used to tell zoom from dolly.

**Gate:** zoom shots under 1 cm from the plate alone; rolling shutter no worse than phase 3.

### Phase 5: pixel refinement
Use the picture itself: build small surface patches from the solved points, render them with the
frame's own blur and rolling shutter, and move the camera until picture and render agree.

**Gate:** camera error at least 25 % lower than phase 4 on the blur and rolling shutter shots.
If it does not get there, the step stays out and the plan says so.

### Phase 6: shot check
- Confidence per frame and per point, from the solve's own mathematics.
- A list of weak frames with the reason and what to add.

**Gate:** the frames marked weak are the ones that are really off (checked against the truth).

### Phase 7: try it
The upgrades in the experimental app as one button, with the old way still there to compare.
Speed check, full test suite on the copy, real shots from the artist.

**Gate:** the artist feels the difference.

### Phase 8: merge
Only on the artist's word. The changes come over from `experiment/build` as a reviewed patch,
then the full test suite runs on the working build.

## Results so far (17 December 2026)

All numbers are on the computer-made shots, from the plate alone, unless stated.

| Phase | Gate | Outcome |
| --- | --- | --- |
| 0 | numbers reproduced | met |
| 1 | rolling shutter under 0.5 cm with perfect tracks | met: 19.9 to 0.26 cm |
| 2 | at most 10 of 144 tracks off | met: 1 to 6 (working build: 6 to 123) |
| 3 | closer than 3DE with perfect tracks on four shots | met |
| 4 | zoom under 1 cm | met: 0.33 and 0.27 cm |
| 5 | 25 % closer on blur and rolling shutter | **missed**: 15 % and 12 % at best. Left out; the code is in `experiment/left_out` |
| 6 | weak frames are the ones really off | met on whole and damaged shots |
| 7 | the artist feels the difference | the artist opened the app and asked for the merge on 19 December; only one real shot was measured |
| 8 | the artist's go | given on 19 December 2026 |

Things to know:

- On the blur shot the camera number changes from one choice of points to the next (12 solves
  on random 60 % of the points: 0.3 to 2.3 cm). One run's number is a sample, not a promise.
  The rolling shutter shot went from 0.34 to 0.72 cm when the matching was made faster, and the blur shot from 0.66 to 0.26.
- The cause of the blur fault in the first version of phase 2 was twofold: the curved streak was
  applied mirrored, and blur was added up in gamma values instead of linear light.
- A zoom with noisy tracks (0.3 px) and few points is still loose. That is a limit of the
  data: the error shrinks in step with the noise. The solver keeps its warning.
- Lens distortion is solved only when its parameters are ticked, as before.
- 18 December 2026: on shot 13 the 14 distant points were kept but not marked "weak depth" when the solve
  left the cameras alone. Fixed, with a test. All 33 points solve; the average deviation is 0.46 px (3DE: 0.44).
- First real shot (shot 13, 76 frames, 50 cm of camera travel): with the artist's keyframes and lens the camera
  path is 0.10 cm from their 3DE camera (after scale and position are lined up), and with the focal length solved
  it gives 37.36 mm against 37.37 in 3DE. From the bare plate, without their points, the shot check rightly warns
  that the camera is loosely held: nearly everything in view is far away.
