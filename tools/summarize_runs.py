"""Сводка по запускам Практики 2: таблица results/runs.csv и график results/learning_curves.png.

Запуск из корня репозитория, после train.py и inference.py для каждого эксперимента:
    python3 tools/summarize_runs.py baseline max_iters_500 box_target_strong qpos_strong gripper_box_off
"""

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOGS = Path("logs")
OUT = Path("results")


def scalar(run_dir: Path, tag: str):
    """Ряд значений TensorBoard-тега; если event-файлов несколько, берётся последнее значение шага."""
    by_step = {}
    for event_file in sorted(run_dir.glob("events.out*")):
        acc = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        acc.Reload()
        if tag in acc.Tags()["scalars"]:
            by_step.update((e.step, e.value) for e in acc.Scalars(tag))
    steps = sorted(by_step)
    return steps, [by_step[s] for s in steps]


def read_run(name: str) -> dict:
    run_dir = LOGS / name
    train_log = (run_dir / "train.log").read_text()
    infer_log = (run_dir / "inference.log").read_text()

    rewards = re.findall(r"Mean reward:\s+([-\d.]+)", train_log)
    iter_times = [float(t) for t in re.findall(r"Iteration time:\s+([\d.]+)s", train_log)]
    success = re.search(r"success rate = (\d+)/(\d+)", infer_log)
    grasps = re.search(r"захватов (\d+)/\d+", infer_log)
    return {
        "run": name,
        "iterations": len(iter_times),
        "final_mean_reward": float(rewards[-1]),
        "train_minutes": round(sum(iter_times) / 60),
        "sr": int(success.group(1)),
        "episodes": int(success.group(2)),
        "grasps": int(grasps.group(1)),
    }


def plot(names, runs):
    fig, (ax_reward, ax_box, ax_sr) = plt.subplots(3, 1, figsize=(9, 11))
    for name in names:
        ax_reward.plot(*scalar(LOGS / name, "Training/mean_reward"), label=name, lw=1.2)
        ax_box.plot(*scalar(LOGS / name, "Episode/box_target"), label=name, lw=1.2)
    ax_reward.set(title="Training/mean_reward", xlabel="итерация")
    ax_box.set(title="Episode/box_target (близость куба к цели)", xlabel="итерация")

    x = range(len(runs))
    ax_sr.bar([i - 0.2 for i in x], [r["sr"] for r in runs], width=0.4, label="успех (< 0,05 м)")
    ax_sr.bar([i + 0.2 for i in x], [r["grasps"] for r in runs], width=0.4, label="захват (> 0,2 м)")
    ax_sr.set_xticks(list(x), [r["run"] for r in runs], rotation=15)
    ax_sr.set(title="Инференс, 10 эпизодов", ylim=(0, 10.5), ylabel="эпизодов")

    for ax in (ax_reward, ax_box, ax_sr):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=120)


def main(names):
    OUT.mkdir(exist_ok=True)
    runs = [read_run(n) for n in names]
    with open(OUT / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]))
        writer.writeheader()
        writer.writerows(runs)
    plot(names, runs)
    for r in runs:
        print(f"{r['run']:<20} reward {r['final_mean_reward']:>8.1f}  SR {r['sr']}/{r['episodes']}  "
              f"захватов {r['grasps']}  {r['train_minutes']} мин")


if __name__ == "__main__":
    main(sys.argv[1:])
