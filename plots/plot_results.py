from pathlib import Path
import json
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUTPUT = Path(__file__).resolve().parent / "figures"
SEEDS = (1337, 42, 2026)
COLORS = ("#08547A", "#007B73", "#935A00")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name):
    fig.tight_layout(rect=(0, .1 if fig.legends else 0, 1, 1))
    fig.savefig(OUTPUT / name, dpi=300, facecolor="white")
    plt.close(fig)


def bar_panels(labels, panels, filename):
    fig, axes = plt.subplots(1, len(panels), figsize=(13.26, 5.3))
    for ax, (title, unit, values, decimals) in zip(axes, panels):
        bars = ax.bar(labels, values, color=COLORS, width=0.62)
        ax.bar_label(bars, fmt=f"%.{decimals}f", padding=3)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_ylim(0, max(values) * 1.18)
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, filename)


def plot_quantization():
    data = read(RESULTS / "02_quantisierung/measurements/messung_zusammenfassung.json")
    variants = [data["variants"][name] for name in ("fp16", "int8", "int4")]
    speed = [v["median_tokens_per_second"] for v in variants]
    weights = [v["weight_file_bytes"] / 2**20 for v in variants]
    memory = [v["peak_cuda_allocated_bytes"] / 2**20 for v in variants]
    bar_panels(["FP16", "INT8", "INT4"], [
        ("Dateigrösse", "MiB", weights, 1),
        ("GPU-Speicher", "Peak-VRAM in MiB", memory, 1),
        ("Geschwindigkeit", "Tokens/s", speed, 0),
    ], "Abbildung_3_Quantisierung.png")


def plot_distillation():
    base = RESULTS / "01_basismodell/measurements"
    original = RESULTS / "03_distillation/measurements"
    followup = RESULTS / "nachtest/distillation/measurements"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, corpus, title in zip(axes, ("fineweb", "wikitext"), ("FineWeb-Edu", "WikiText-103")):
        baseline = read(base / f"basismodell_{corpus}-test.json")["perplexity"]
        ax.axhline(baseline, color=COLORS[0], linestyle="--", label="Basismodell")
        ax.text(1.3, baseline, f"{baseline:.2f}".replace(".", ","), color=COLORS[0], va="bottom",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        for group, label, color, offset in (("control", "Control", COLORS[1], -.2),
                                             ("student", "Distilled Student", COLORS[2], .2)):
            main = [read(original / f"{group}-seed{seed}_{corpus}-test.json")["perplexity"] for seed in SEEDS]
            new = [read(followup / f"{group}-seed{seed}-{corpus}.json")["perplexity"] for seed in SEEDS]
            bars = ax.bar([offset, 1 + offset], [mean(main), mean(new)],
                          yerr=[stdev(main), stdev(new)], width=.36, color=color, label=label, capsize=4)
            ax.bar_label(bars, labels=[f"{mean(v):.2f}".replace(".", ",") for v in (main, new)], padding=6)
        ax.set_xticks([0, 1], ["Hauptversuch", "Nachtest"])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
        ax.set_title(title)
        ax.set_ylabel("Perplexity (kleiner = besser)")
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "Abbildung_5_Distillation.png")


def plot_moe():
    folder = RESULTS / "04_moe/measurements"
    models = ("olmo1b", "olmoe", "olmo7b")
    efficiency = [read(folder / f"{model}.json") for model in models]
    quality = [read(folder / f"{model}-bpb-2026-12-16.json") for model in models]
    for result in quality:
        if result["tokens_scored"] != result["expected_tokens"]:
            raise ValueError("Unvollständige BPB-Messung")
    bar_panels(["OLMo-2 1B\n(dicht)", "OLMoE 1B-7B\n(MoE)", "OLMo-2 7B\n(dicht)"], [
        ("Geschwindigkeit", "Tokens pro Sekunde", [m["median_tokens_per_second"] for m in efficiency], 1),
        ("GPU-Speicher", "Peak-VRAM in GB", [m["peak_cuda_allocated_bytes"] / 1e9 for m in efficiency], 2),
        ("Qualität", "Bits pro Byte (kleiner = besser)", [m["bits_per_byte"] for m in quality], 4),
    ], "Abbildung_6_MoE.png")


def plot_pretraining():
    values = read(RESULTS / "01_basismodell/records/validation.json")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([v["step"] for v in values], [v["val_loss"] for v in values], color=COLORS[0])
    final = values[-1]
    ax.scatter(final["step"], final["val_loss"], color=COLORS[0])
    ax.annotate(f"Ende: {final['val_loss']:.2f}", (final["step"], final["val_loss"]),
                xytext=(-90, 45), textcoords="offset points", arrowprops={"arrowstyle": "-"})
    ax.set_xlabel("Trainingsschritt")
    ax.set_ylabel("Validierungsverlust")
    ax.set_xlim(0, 19000)
    ax.set_ylim(3.5, 6.7)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "Abbildung_7_Pretraining.png")


def plot_validation():
    data = read(RESULTS / "03_distillation/measurements/validation.json")
    baseline = read(RESULTS / "01_basismodell/records/validation.json")[-1]["val_loss"]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.9), sharey=True)
    for ax, stage in zip(axes, ("hauptversuch", "nachtest")):
        for group, title, color in (("control", "Kontrolle", COLORS[0]), ("student", "Student", COLORS[2])):
            branch = "teacher" if stage == "hauptversuch" and group == "student" else group
            runs = [data[f"{stage}/{branch}-seed{seed}"] for seed in SEEDS]
            steps = [v["step"] for v in runs[0]]
            losses = [mean(run[i]["val_loss"] for run in runs) for i in range(len(steps))]
            ax.plot(steps, losses, color=color)
            ax.text(steps[-1] + 60, losses[-1], title, color=color, va="center")
        ax.axhline(baseline, color="gray", linestyle="--")
        ax.text(85, baseline - .025, f"Basismodell ({baseline:.2f})", color="gray")
        ax.set_xlim(0, 5600)
        ax.set_ylim(3.75, 4.35)
        ax.set_xlabel("Trainingsschritt")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Hauptversuch (Lernrate $10^{-4}$)")
    axes[1].set_title("Nachtest (Lernrate $3\\cdot10^{-5}$)")
    axes[0].set_ylabel("Validierungsverlust (FineWeb-Edu)")
    save(fig, "Abbildung_8_Distillation_Validation.png")


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    plot_quantization()
    plot_distillation()
    plot_moe()
    plot_pretraining()
    plot_validation()
