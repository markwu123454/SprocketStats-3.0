# Camera-View-Split Approaches

Companion to `pipeline/00_split_views.py`. That file's docstring covers the
active guillotine algorithm in detail; this document is about *alternatives*
to it -- what's been tried instead, and how it compared. Follows the format
of `tag_detection_research.md`.

---

## The problem

FRC broadcasts composite 2-3 camera feeds into one frame. Given a video, find
the bounding rectangle of each embedded camera view. Constraints:

- Most districts render a static CG border/scoreboard strip between feeds;
  Texas (match7, match8 in the local test set) does not -- feeds are
  composited edge-to-edge with no separating graphic.
- Layout can change mid-match (match3, a 2025 event, shifts layout for the
  last ~25s of endgame).
- Whatever's left after splitting still needs CG panels (sponsor rotators,
  scorebugs) excluded -- they pass geometric detection but aren't camera
  content.

The active implementation (`find_camera_rects` in `00_split_views.py`) is a
two-level **guillotine**: row-wise temporal-range variance finds horizontal
separator bands, then each row strip is split column-wise the same way.
Every separator must span the full width/height of its strip. That's a
structural limitation, not a tuning one: it can't represent a seam that
doesn't span the whole frame (Texas), and the file has a second,
**NOT WIRED IN** attempt at fixing this (`_activity_seam_segments` /
`_cluster_seam_segments` / `_filter_seam_lines` / `_connect_regions`) that
is documented as unfinished -- see that file's module-level comment above
`_connect_regions` for exactly what was tried and why it didn't work
(short version: per-edge threshold decisions plus union-find merging are
fragile to a single weak link, which lets union-find's transitivity bridge
two genuinely different regions back into one).

Test set: `match1.mp4` .. `match10.mp4` at the repo root. See
`project_homography_test_matches` in memory (or ask -- this doc doesn't
duplicate the per-match characteristics) for what's atypical about which
match.

---

## Approach tried: motion-correlation grid clustering

`homography/experiments/motion_corr_split.py`. Full algorithm description is
in the file's module docstring; summary:

1. Downsample the frame to a coarse grid (default 48px cells) and get a
   per-cell brightness signal across N sampled frames.
2. For every grid-adjacent cell pair, decide same-feed vs. different-feed
   using two signals: correlation of frame-to-frame brightness *delta*
   (independent motion -> different feeds) and mean-color distance (dissimilar
   content -> different feeds). These are the same two signals
   `00_split_views.py`'s unwired `_seam_is_independent` /
   `_seam_content_dissimilarity` already use for candidate seam *lines* --
   generalized here to every grid *edge* instead of a few hand-picked line
   candidates.
3. Union-find over the grid using that per-edge decision. No guillotine
   constraint -- a boundary only needs to hold where two cells are actually
   adjacent, so a partial-span seam needs no special case.
4. Absorb small stray components into their largest neighbor, bounding-box
   what's left, filter by area, run the existing CG-entropy exclusion.

**Motivation**: directly solves the guillotine's structural limitation
(no full-span requirement), while reusing signals the codebase had already
validated -- at least for line candidates -- rather than inventing a new one.

### Tuning notes (the interesting part)

The first version (temporal correlation AND color dissimilarity, both
per-edge, no smoothing) collapsed **every** match to a single view: raw
per-cell brightness-delta correlation is dominated by local motion noise (a
ball or robot passing through one cell), so it reads as "independent" almost
everywhere, not just at real seams -- and a single cell along an otherwise-real
seam failing the joint threshold is enough for union-find to bridge the whole
seam back together (confirmed directly on match1: only 17/40 columns along
the true seam passed the AND test).

Spatially box-blurring each frame's delta map before correlating (3x3 cells)
fixed the noise floor dramatically -- on match1 it raised in-view correlation
from ~0.03-0.15 to ~0.6-0.9, while the real seam stayed low (~0.24-0.27) and
became a clean, near-100%-coverage cut. Directional smoothing of the
resulting correlation/dissimilarity maps (average along the seam's own
direction, the same trick `_activity_seam_segments` already uses) helped
further. Switching color-dissimilarity from an AND-requirement to an OR
(temporal independence alone was doing almost all the real work; requiring
color to *also* cross a threshold at every single edge was the actual
bottleneck, since a real seam's average color isn't reliably different from
its surroundings) got match1 to correctly find its main horizontal seam.

That tuning was validated on **one match** and did not generalize -- see
results below.

### Results (n_frames=120, cell_px=48, corr<0.45 or dissim>0.20)

| match | baseline (guillotine) | motion-corr | outcome |
|---|---|---|---|
| 1 | 3 views (main + 2 bottom, ~47px gap) | 2 views (main + merged bottom) | found the wide horizontal seam; missed the ~47px vertical one between the bottom pair |
| 2 (higher quality) | 3 views | 2 views (same pattern as match1) | same partial result -- higher footage quality didn't change the outcome |
| 3 (2025, endgame layout shift) | 2 views (main + full-width bottom) | **1 view (collapsed)** | missed the one real seam entirely |
| 4 | 3 views | **1 view (collapsed)** | same layout family as match1/2; total miss |
| 5 (2024) | 3 views | **1 view (collapsed)** | total miss |
| 6 (~662px CG gap -- the *easiest* case in the set) | 3 views | **1 view (collapsed)** | missed even a very wide, unambiguous gap |
| 7 (Texas, no border) | 4 views (baseline still finds splits here without a CG border) | **1 view (collapsed)** | failed on the exact case this approach was proposed to fix |
| 8 (Texas, no border, 4s start offset) | 2 views | **1 view (collapsed)** | same as match7; CG-exclusion correctly flagged and dropped an intro-slate region (entropy 5.35) even though the split itself failed |
| 9 (single view) | n/a, single view expected | 1 view (box ~89% of frame, not full) | correctly avoided hallucinating a split -- the low bar here |
| 10 | n/a, no cached baseline (typical layout, 3 views expected from the visual) | 1 view, `fill=0.72` (ragged, ~28% of its bounding box isn't actually its own cells) | some internal fragmentation happened but nothing survived as a clean separate rectangle |

**2 of 10 partial, 7 of 10 total collapse, 1 of 10 trivially correct** (no
split needed). Raw outputs: `homography/experiments/out/match*.json` +
`*_motioncorr.jpg` (left panel = raw grid-cluster coloring, right = final
boxes).

### Conclusion

This does not beat the baseline. Two findings matter more than the score:

1. **It failed on Texas (match7, match8)** -- the borderless case it was
   specifically proposed to handle better. The baseline's guillotine, which
   has no principled way to find a borderless seam at all, still outperforms
   it there (4 and 2 views respectively vs. 1). Whatever the baseline is
   keying on for Texas isn't captured by this approach.
2. **Match-to-match variance is high even within the "easy" bordered-layout
   group.** match1/match2 (partial success) and match4/match6/match10
   (total collapse) are the same layout family -- match6 even has the widest,
   least ambiguous CG gap in the whole test set and still collapsed. This is
   the same threshold-fragility/transitivity failure mode the codebase's own
   parked `_connect_regions` experiment already hit and documented (see
   `00_split_views.py`), now independently reproduced by a differently-built
   approach. That's a real signal: the fragility looks structural to
   "per-edge threshold + union-find merge" as a strategy on this kind of
   footage, not a symptom of any one implementation's threshold choices.

Not pursued further: per-cell temporal-independence, even after two rounds
of smoothing to fix its noise floor, isn't a reliable enough per-edge signal
on its own footage-to-footage, and color dissimilarity turned out to add
more bottleneck than signal when required jointly. A finer grid (24px cells,
tried on match1) made things *worse* (full collapse), consistent with the
noise-floor diagnosis -- there isn't obvious room to fix this by turning the
same two knobs harder.

---

## Approaches proposed but not yet tried

From the original 3-approaches discussion (not drafted):

- **Template/fingerprint caching per broadcast source** -- hash a district's
  CG border tiles once solved correctly, match new videos from the same
  source against the cached fingerprint before falling back to per-video
  statistics.
- **Small learned detector** -- YOLO-seg or a plain bbox detector trained on
  labeled frames spanning known district layouts, reusing the repo's
  existing `yolo/` training infra. Given the motion-correlation approach's
  failure on Texas specifically, and that Texas is a known, recurring,
  identifiable minority case (not one-off noise), this is probably the more
  promising next thing to try if the guillotine's Texas limitation needs an
  actual fix rather than a documented gap.
