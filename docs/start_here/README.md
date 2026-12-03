# Start here: how SprocketStats 3.0 works

SprocketStats watches FRC match video and pulls out data on every robot
automatically. This page is a map of the repo: what each folder does, how the
pieces connect, and how to get it running. The [root README](../../README.md) is the
full design. Code:
[github.com/markwu123454/SprocketStats-3.0](https://github.com/markwu123454/SprocketStats-3.0)

**Two programs share this code.** Program A reads official broadcast video with no
manual work. Program B takes our own hand-filmed video from one or more angles,
where some manual setup per match is fine.

## The big picture

Two halves run today. One works out the camera and the match clock, the other
follows the robots and names them. Everything inside the dotted box is approved
design that hasn't been built yet.

```mermaid
flowchart TB
    BS["<b>better_sampling/</b><br/>Downloads the match video from YouTube and gets the six teams in it (three red, three blue) from The Blue Alliance (TBA)."]
    subgraph CAM["The camera and the clock"]
        direction TB
        BC["<b>broadcast/</b><br/>Reads the TV feed itself: match phases from the field sounds, where each camera feed sits in the frame, and the numbers on the scoreboard."]
        HO["<b>homography/</b><br/>Finds the AprilTags around the field and works out where the camera is, so any pixel can be turned into a spot on the field."]
        BC --> HO
    end
    subgraph ROB["The robots"]
        direction TB
        HR["<b>hrnet/</b><br/>Puts one dot under every robot, red or blue, 10 times a second."]
        MT["<b>mtmct/</b><br/>Links the dots frame to frame into one track per robot."]
        OC["<b>ocr/</b><br/>Reads bumper numbers and names each track with its team."]
        YO["<b>yolo/</b><br/>robot boxes, not used yet"]
        HR --> MT <--> OC
    end
    CO["Phase times, a score and clock timeline, and the camera pose.<br/><code>broadcast/data/</code> <code>homography/data/</code>"]
    RO["Every robot's path with its team number (still in image pixels).<br/><code>mtmct/data/tracks/&lt;match&gt;.json</code>"]
    TODO["<b>Not built yet</b>: the approved design for what comes next<br/>• Tracks on the field in meters, using the camera pose<br/>• Scoring: which robot scored what<br/>• Analytics: cycle times, autos, defense, heatmaps<br/>• <b>hmm/</b>: learn what robots do from their tracks"]
    MP["<b>match_prediction/</b><br/>A separate pipeline that predicts match results from Statbotics, TBA and scouting data. Built to take SprocketStats data later."]
    BS --> CAM
    BS --> ROB
    CAM --> CO
    ROB --> RO
    CO -.-> TODO
    RO -.-> TODO
    TODO -.-> MP
    classDef out fill:#fff4cc,stroke:#d4a106,color:#1f2328
    classDef trained stroke-dasharray: 6 4
    classDef todo fill:#f6f8fa,stroke:#8c959f,stroke-dasharray: 2 3,color:#59636e
    class CO,RO out
    class YO trained
    class TODO todo
```

Solid box: runs today. Dashed: trained, not plugged in. Dotted: design only, not
built. Yellow: what it saves.

## How every module is laid out

Each module folder is split the same way, and imports only flow toward `run/`.
That keeps the per-match code free of training and plotting code, so those can
change without breaking a match run.

Every module folder (`ocr/` shown) has the same four parts:

| Folder | What's in it |
|---|---|
| `train/` | Builds what `run/` loads: model checkpoints, templates, field layouts. Run once in a while. |
| **`run/`** | **The steps that run on every match. The only part other modules may import.** |
| `debug/` | Viewers, probes and tests. |
| `data/` | Big files: checkpoints, templates, match outputs. Synced to Hugging Face, not git. |

Who can import what:

```mermaid
flowchart TB
    TRAIN["<b>train/</b>"] -- imports --> RUN
    DEBUG["<b>debug/</b>"] -- imports --> RUN
    RUN["<b>run/</b>"] -. never .-x TRAIN
    OTHER["another module, like <code>mtmct/</code>"] -- "only through ocr.run" --> RUN
    classDef run fill:#fff4cc,stroke:#d4a106,color:#1f2328
    class RUN run
    linkStyle 2 stroke:#d1453b,color:#d1453b
```

Code goes to GitHub with normal git. `data/` folders go to Hugging Face with
`hf_sync.py`.

## Reading the broadcast (`broadcast/`)

A broadcast frame packs two or three camera feeds and a scoreboard into one
picture. `broadcast/` pulls them apart, reads the scoreboard, and listens to the
audio for the field's official sounds.

![A broadcast frame: camera feeds found by split_views.py, the scoreboard read by detect_overlay, read_overlay and identify_fields, and field sounds found by detect_phases.py](broadcast.svg)

## Finding the camera (`homography/`)

To turn a pixel into a real spot on the field, we need to know exactly where the
camera is and how zoomed in it is. The AprilTags around the field give that away.

![detect_tags.py finds the AprilTags in each view; solve_pose.py fits the camera's zoom and position so a pixel maps to a spot on the field](homography.svg)

## Two models, two jobs (`hrnet/` and `yolo/`)

The dot is the only thing that gives an accurate floor position, but it vanishes
whenever the bumper is blocked. A box around the whole robot survives that, which
makes it better for keeping track of who is who.

![The dot from hrnet gives the exact floor position but disappears when the bumper is hidden; the box from yolo covers the whole robot and survives](dot_and_box.svg)

## Following and naming each robot (`mtmct/` and `ocr/`)

When the tracker isn't sure two robots stayed on their own tracks, it cuts the
tracks instead of guessing. An extra cut costs little, because naming can give
both pieces the same team. A missed swap would name a whole track after the wrong
robot.

![Spot, track, read, cut, name: two robots' tracks are cut where they could have swapped, and each piece is named by scoring the three candidate teams against its bumper reads](track_and_name.svg)

## How the dot model learns (`hrnet/` training loop)

HRNet is trained with an active-learning loop: after the first round, people fix
the model's guesses in Label Studio instead of placing every dot by hand.

```mermaid
flowchart LR
    LS["<b>1 Label Studio</b><br/>People click a dot under each robot, red or blue."]
    PD["<b>2 pull_dataset.py</b><br/>Downloads the labels, plus the images from Cloudflare R2 (150 GB)."]
    TR["<b>3 train.py</b><br/>Trains HRNet, then tests it on a whole season it never saw.<br/>Saves <code>hrnet/data/checkpoints/best.pt</code>"]
    PL["<b>4 prelabel.py</b><br/>Puts the model's guesses into Label Studio for people to fix."]
    LS --> PD --> TR --> PL --> LS
```

Every round the model gets better, so fixing its guesses gets faster.

## Getting started

1. Clone the repo, install [uv](https://docs.astral.sh/uv/), then run `uv sync`
   from the repo root. It builds `.venv` with every module installed.
2. Put your `TBA_API_KEY` in a `.env` file at the repo root.
3. Log in to Hugging Face once with `.venv\Scripts\hf auth login`, then run
   `python hf_sync.py pull` to download the models and templates.
4. Track a match: `python -m mtmct.run.track_robots <match_key>`
5. Watch the result as a labelled video: `python -m mtmct.debug.render_tracks <match_key>`

## House rules

- Add a package with `uv add --group <module> <package>`. A plain `uv pip install`
  gets wiped by the next `uv sync`.
- Split data by season or by match, never by frame. Frames next to each other are
  near copies, so a frame split leaks test answers into training.
- Files on Hugging Face never change silently. Replacing one takes `--override`,
  because other people may already be building on it.
- `README.md` holds the approved design. `IDEAS.md` is unapproved. Ask before
  building toward anything that isn't built yet.

## Words you'll hear

| Term | Meaning |
|---|---|
| **TBA** | The Blue Alliance: match schedules, teams and results for every FRC event. |
| **Alliance** | The three robots on one side of a match, red or blue. |
| **Bumper** | The padded frame around a robot, printed with its team number. |
| **AprilTag** | Printed black and white square codes placed around the field. |
| **Keypoint, heatmap** | A keypoint is one point the model predicts. The heatmap is its map of where points might be, with a peak at each one. |
| **Pose, homography** | Pose is where the camera sits and points. The homography is the math that turns a pixel into a field position. |
| **Track** | One robot's chain of positions over time. |
| **Auto, teleop, endgame** | Match phases: robots drive themselves, then drivers take over, then the final stretch. |
| **Statbotics** | A site that rates teams with EPA, an estimate of the points each team adds. |
