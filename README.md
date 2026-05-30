# HeroBot — a three-paradigm ML agent for DungeonMazeWorld

A single agent design that exercises **all three** classical
machine-learning paradigms on the same problem: a robot called
**HeroBot** that must operate intelligently in a dungeon world.

1. **Visual perception** — *supervised* — classify 5 entity species
   from RGB images.
2. **Behavioural profiling** — *unsupervised* — discover behavioural
   archetypes from sensor / stat features.
3. **Maze navigation** — *reinforcement learning* — find the goal in
   the official DungeonMazeWorld environment.

Each task implements **two algorithms** and compares them against an
appropriate baseline. The two notebooks at the root of this repo
contain the full written report (analysis, key numbers, critical
discussion) and the full executable code — **both render inline on
GitHub**, no clone needed.

---

## Headline results

### 1. Visual species recognition · 5,612 train / 1,203 val / 1,203 test

Pair-wise model agreement on the 1,203 test images:

| Outcome | Count |
|---|---:|
| Both correct | 1,193 |
| HOG + Linear SVM correct, CNN wrong | 6 |
| HOG + Linear SVM wrong, CNN correct | 3 |
| Both wrong | 1 |

The classical handcrafted pipeline (HOG + colour-histogram + Linear
SVM, 2,940-d features) was **slightly stronger than the compact CNN
(1.73 M params) in this run** — counterintuitive but real, and
discussed honestly in the report rather than glossed over. CNN best
validation accuracy: **0.9975 at epoch 15**.

### 2. Behavioural archetype clustering · 10,000 samples × 10 features

K-Means and GMM with K=5 produced **near-identical clusters**, and
both aligned strongly with the held-out species labels (ARI / NMI
computed post-hoc). Internal metrics suggested *more than* 5 clusters
were warranted — the K=5 choice is treated as a *semantic* decision
rather than the internal-metric optimum, and the report says so.

### 3. Maze navigation · official DungeonMazeEnv, 16×16 grid

Q-learning learns a **BFS-optimal** policy on the training maze:

| Setting | Policy | Success | Steps | Path efficiency vs BFS oracle |
|---|---|---:|---:|---:|
| Training maze | **Q-learning** | **1.0** | **61.0** | **1.0** (matches BFS) |
| Training maze | SARSA | 0.0 | 300.0 | — |
| Training maze | Random policy | 0.0 | 300.0 | — |
| **Unseen maze seeds** | Q-learning | **0.0** | 300.0 | — |
| Unseen maze seeds | SARSA | 0.0 | 300.0 | — |
| Unseen maze seeds | Random policy | 0.0 | 300.0 | — |

Q-learning sample efficiency: first success at episode 305, rolling
success rate ≥ 0.80 by episode 460. The report is honest about the
failure mode: **tabular RL memorises the maze but does not transfer**.
All three policies fail on unseen mazes; the discussion attributes
this not just to missing Q-table entries but to *"a lack of
transferable maze-solving strategy"* — a more useful framing than just
reporting the gen gap.

---

## Approach

### Task 1 — Visual perception (supervised)

| Model | Pipeline | Key params |
|---|---|---|
| **A: HOG + Linear SVM** | `rgb2gray → hog → ⊕ colour-histogram → StandardScaler → LinearSVC` | HOG: 9 orient, 8×8 cells, 2×2 blocks, L2-Hys. SVM: C=1.0, `class_weight='balanced'` |
| **B: Compact CNN** | 3× `(Conv→BN→MaxPool)` (32 → 64 → 128) + Flatten + Dense(128) + Dropout(0.35) + softmax(5) | 1.73 M params, Adam @ 1e-3, augmentation: `RandomFlip / RandomRotation(0.05) / RandomZoom(0.08)` |

Class weights are computed from the training labels so the loss
upweights minority classes (`wingedrat` class weight = 2.7443). The
majority-class baseline confirms both models genuinely learn beyond
class imbalance.

### Task 2 — Behavioural profiling (unsupervised)

* **10 numeric features**: `stench, sound, intelligence, weight,
  height, strength, heat, magic, flight, bribe`.
* **Preprocessing**: `log1p` on `bribe` (skewed), median imputation
  (small ~0.3 % missing values), `StandardScaler`.
* **Model A — KMeans** (`n_init=50`).
* **Model B — GMM** (full covariance, `n_init=10`), plus GMM
  soft-assignment uncertainty analysis per cluster.
* K selection via elbow + silhouette + within-cluster sum-of-squares.

### Task 3 — Maze navigation (reinforcement learning)

* **Environment**: official `DungeonMazeEnv` (gym-style), wrapped to
  expose a compact tabular state `s = (x, y, direction)` and the three
  official actions (`turn_right`, `turn_left`, `move_forwards`).
* **Reward shaping**: `+100` goal, `-1` step, `-5` collision — where
  collision is detected as a forward action that didn't change position.
* **Model A — SARSA** (on-policy TD control).
* **Model B — Q-learning** (off-policy TD control).
* Shared ε-greedy schedule (`ε_start → ε_end` exponential decay) so
  the only difference between the two is the TD target.
* **BFS shortest-action oracle** computed from the known maze
  topology, used as the optimality reference for the path-efficiency
  metric.
* Robust evaluation: random-policy baseline averaged over rollouts;
  greedy evaluation **does not mutate** the Q-table on unseen states,
  avoiding a subtle bookkeeping bug.

Metrics reported per policy: success rate, mean steps, mean reward,
mean collisions, BFS excess steps, path efficiency, unseen-state rate.

---

## What's in this repo

```
.
├── 01_report.ipynb              # Written report — results, tables,
│                                # code excerpts, critical discussion
├── 02_code_implementation.ipynb # Full executable workflow —
│                                # re-run to reproduce every result
├── requirements.txt
└── README.md
```

GitHub renders both notebooks inline — every figure, table, learning
curve, and confusion matrix is viewable in the browser without
cloning.

---

## Reproducing the work

The notebooks need two data files that aren't committed (they're part
of the original dataset and not redistributable):

* `dungeon_images_colour80.zip` — 8,018 RGB images at 80 × 80
* `dungeon_sensorstats.csv` — 10,000 × 11 sensor / stat samples

Task 3 also depends on the external **`DungeonMazeEnv`** repository
(referenced in §2.3 of `01_report.ipynb`).

```bash
pip install -r requirements.txt
# Place dungeon_images_colour80.zip and dungeon_sensorstats.csv
# alongside the notebooks, then:
jupyter notebook 02_code_implementation.ipynb
```

Running `02_code_implementation.ipynb` top-to-bottom reproduces every
table and figure in `01_report.ipynb`.

---

## Why this matters as a portfolio piece

* A **single coherent agent story** across supervised, unsupervised,
  and reinforcement learning — exercises every classical ML paradigm
  in one codebase.
* Every task has two model variants **plus an honest baseline**
  (majority-class classifier · KMeans-vs-GMM symmetric comparison ·
  BFS oracle + random policy).
* **Honest reporting** of the counterintuitive HOG+SVM > CNN finding
  and the RL generalisation failure — not just cheerleading the wins.
* Concrete future-work proposals: Dyna-Q / Prioritised Sweeping for
  sample efficiency, multi-seed training for RL generalisation,
  ResNet / MobileNet transfer learning, and integration of the three
  modules into one autonomous decision loop.

A solo project by **Yaqi Zhao**.
