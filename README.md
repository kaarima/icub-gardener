# icub, the little gardener 🌱

**site:** [kaarima.github.io/icub-gardener](https://kaarima.github.io/icub-gardener/)

a simulated iCub robot picks up a watering can with its five-finger hand and waters plants.
you say "water the left plant, just a little" and it does. most of the time.
the water is little particles, because apparently i like suffering.

all of this runs on a laptop with a 4 GB GPU. yes really. no, i don't want to talk about it.

![the expert waters the left plant: scene, eye and wrist cameras, 3x speed](docs/media/expert_episode.gif)

*one demo, "give the left plant a lot of water", as the robot sees it. 3x speed, because it's slow. made with `scripts/make_readme_gif.py`.*

## how it works

1. a scripted robot (the "expert") does the task the boring hand-written way: reach, grab, lift, carry, pour, put back, let go.
2. i record it doing that 200 times.
3. a learned policy (ACT) watches the 200 recordings and tries to copy it.
4. next: SmolVLA, so it actually understands the words.

built with threepp, PhysX, Warp (the water) and LeRobot. cuRobo is "planned", which means not yet.

![one recorded episode with the real iCub meshes](docs/media/2026-11-09_real_icub_sheet.png)

## where it's at

| thing | status |
|---|---|
| iCub in PhysX, fingers that move on their own | done |
| grabbing the can with friction only (thumb closes last, it's dramatic) | done |
| water particles, counted per pot | done |
| scripted expert | done, 50/50 on scenes it never saw |
| wrist camera, real iCub meshes, actual plants | done |
| 200 demos in LeRobot format | done, public: [Kimaa6/icub_gardener_v1](https://huggingface.co/datasets/Kimaa6/icub_gardener_v1) |
| ACT + task ID | 41/50 on new scenes |
| 400 demos (v2) | public: [Kimaa6/icub_gardener_v2](https://huggingface.co/datasets/Kimaa6/icub_gardener_v2). ACT got *worse* on it (23/50 vs 41/50). more data, less skill. still figuring out why |
| SmolVLA | fine-tuning on v1 in a Colab notebook |
| cuRobo | not started. it's fine |

## numbers

all in sim, random scenes. i tune on seeds 0-49 and test once on seeds 5000-5049, no cheating.
brackets are 95% intervals.

| | dev (0-49) | held-out (5000-5049) |
|---|---|---|
| **expert: success** | 50/50 = 100% (93-100%) | 50/50 = 100% (93-100%) |
| expert: right amount of water | 50/50 | 50/50 |
| **ACT + task ID: success** | 39/50 = 78% (65-87%) | 41/50 = 82% (69-90%) |
| ACT: right amount of water | 27/50 | 19/50 |
| ACT: waters the wrong plant | 0/50 | 0/50 |

"success" = at least 70% of the water lands in the right pot, the can ends up standing on the table,
only the hand touches stuff, and it finishes in time.

it never picks the wrong plant, so at least it listens. it just can't aim (7 of the 9 fails are water
missing the pot) and "just a little" is hard for it. same honestly. full tables in [docs/results.md](docs/results.md).

## stuff that's not perfect

- **the can is usually close to the robot.** layouts where the can or the open hand would hit a pot get redrawn, so it doesn't cover the full ±8 cm yet. cuRobo should fix that. one day.
- **time limit is 45 s**, not the 30 s i planned. expert episodes take about 43 s. it's a relaxed gardener.
- **you can't see the water level** in the camera images, the can is solid.
- **the water doesn't push back on the can.** its weight is added at the start and stays the same during the pour.
- **small pot bumps (under 10 N) aren't counted**, because i can't tell them apart from fingers touching the can.

## setup

two conda envs, because LeRobot wants different PyTorch and NumPy versions and i'm not fighting that:

- `gardener` for sim and recording (`environment.yml`)
- `gardener-train` for LeRobot 0.4.4

the iCub model comes from [icub-models](https://github.com/robotology/icub-models) and lives outside this repo.
build the two URDFs with `scripts/make_gardener_urdf.py` and `scripts/fit_hand_colliders.py`.

## try it

```bash
# in the gardener env
python scripts/run_expert.py --seed 1 --instruction "Water the right plant."   # one episode
python scripts/watch_expert.py --seed 1 --instruction "Water the right plant." # same, but you get to watch
python scripts/eval_expert.py --episodes 50 --workers 4                        # test on the dev seeds
python scripts/eval_expert.py --workers 4 --progress data/eval/dev.jsonl       # same, saves each seed as it goes
python scripts/eval_policy.py CKPT --first-seed 0 --progress data/eval/act_dev.jsonl   # test a trained policy
python scripts/watch_expert.py --seed 1 --instruction "Water the right plant." --policy CKPT   # watch a policy
python scripts/record_episodes.py --count 20 --workers 2                       # record good episodes
python scripts/test_pour.py --tilt 60                                          # just pouring, no robot

# in the gardener-train env (clear your ROS PYTHONPATH first if you have one)
env -u PYTHONPATH python scripts/to_lerobot.py
env -u PYTHONPATH python scripts/check_dataset.py
```

`CKPT` is a checkpoint folder from training, like `outputs/act/checkpoints/080000/pretrained_model`.

### if an eval gets killed halfway

50 seeds take 30-60 min, so stuff happens. with `--progress FILE.jsonl` each seed is saved the second it finishes.

just run the **exact same command** again. it says `resuming: N of 50 seeds already in FILE`, runs the
missing ones, and prints the full report.

- saved seeds are only reused if seed, instruction and options all match. change a setting = starts from zero. use one file per setting anyway, future you will thank you.
- a seed that got killed mid-episode isn't saved, it just runs again.
- want to start over? delete the `.jsonl`.
- the report only prints at the very end, so keep `| tee report.txt` on the command.
