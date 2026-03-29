"""
Plotting utilities — extended to support partial output bit comparisons.
All original functions are preserved unchanged.
New functions added:
  plot_output_bits_comparison()  -- accuracy/hamming curves per output size
  plot_output_bits_heatmap()     -- rounds x output_sizes heatmap per model
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PLOT_DIR = Path(__file__).parent.parent / "outputs" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Colour/marker cycle for output_bits curves
_OB_COLORS  = {64: "#1565C0", 32: "#2E7D32", 16: "#E65100", 8: "#6A1B9A"}
_OB_MARKERS = {64: "o",       32: "s",       16: "^",       8: "D"}


# ── Existing functions (unchanged) ─────────────────────────────────────────────

def plot_accuracy_vs_rounds(results: dict, cipher_name: str, save: bool = True) -> None:
    """Plot bit accuracy vs rounds for multiple models. results: {model: {rounds, accuracy}}."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for model_name, data in results.items():
        ax.plot(data["rounds"], data["accuracy"], marker="o", label=model_name)
    ax.axhline(y=0.5,  color="red",    linestyle="--", alpha=0.6, label="Random (50%)")
    ax.axhline(y=0.52, color="orange", linestyle=":",  alpha=0.6, label="Stop threshold (52%)")
    ax.set_xlabel("Number of Rounds"); ax.set_ylabel("Bitwise Accuracy")
    ax.set_title(f"{cipher_name}: Bitwise Accuracy vs Rounds")
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylim(0.45, 1.05)
    plt.tight_layout()
    if save:
        fp = PLOT_DIR / f"{cipher_name}_accuracy_vs_rounds.png"
        fig.savefig(fp, dpi=150)
        print(f"  [plot] Saved: {fp.name}")
    plt.close(fig)


def plot_hamming_vs_rounds(results: dict, cipher_name: str,
                           block_size: int, save: bool = True) -> None:
    """Plot mean Hamming distance vs rounds for multiple models."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for model_name, data in results.items():
        ax.plot(data["rounds"], data["hamming"], marker="s", label=model_name)
    ax.axhline(y=block_size / 2, color="red", linestyle="--", alpha=0.6,
               label=f"Random ({block_size//2} bits)")
    ax.set_xlabel("Number of Rounds"); ax.set_ylabel("Mean Hamming Distance (bits)")
    ax.set_title(f"{cipher_name}: Hamming Distance vs Rounds")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        fp = PLOT_DIR / f"{cipher_name}_hamming_vs_rounds.png"
        fig.savefig(fp, dpi=150)
        print(f"  [plot] Saved: {fp.name}")
    plt.close(fig)


def plot_loss_curve(train_losses: list, val_losses: list,
                    cipher_name: str, model_name: str,
                    rounds: int, output_bits: int = 64,
                    save: bool = True) -> None:
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, label="Train Loss")
    ax.plot(epochs, val_losses,   label="Val Loss", linestyle="--")
    ax.set_xlabel("Epoch"); ax.set_ylabel("BCE Loss")
    ax.set_title(f"{cipher_name} | {model_name} | r={rounds} | out={output_bits}b: Loss Curve")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        fp = PLOT_DIR / f"{cipher_name}_{model_name}_r{rounds}_ob{output_bits}_loss.png"
        fig.savefig(fp, dpi=150)
    plt.close(fig)


def plot_summary_heatmap(summary: dict, cipher_name: str, save: bool = True) -> None:
    """Heatmap: rows=models, cols=rounds, values=accuracy. summary: {model:{round:acc}}."""
    models     = list(summary.keys())
    all_rounds = sorted({r for m in summary.values() for r in m.keys()})
    data = np.full((len(models), len(all_rounds)), np.nan)
    for i, m in enumerate(models):
        for j, r in enumerate(all_rounds):
            if r in summary[m]:
                data[i, j] = summary[m][r]
    fig, ax = plt.subplots(
        figsize=(max(8, len(all_rounds)*0.9), max(4, len(models)*0.8)))
    im = ax.imshow(data, vmin=0.5, vmax=1.0, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(all_rounds)))
    ax.set_xticklabels([f"r={r}" for r in all_rounds])
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
    ax.set_title(f"{cipher_name}: Accuracy Heatmap (Model x Rounds)")
    plt.colorbar(im, ax=ax, label="Bit Accuracy")
    for i in range(len(models)):
        for j in range(len(all_rounds)):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i,j]:.2f}", ha="center", va="center", fontsize=8)
    plt.tight_layout()
    if save:
        fp = PLOT_DIR / f"{cipher_name}_heatmap.png"
        fig.savefig(fp, dpi=150)
        print(f"  [plot] Saved: {fp.name}")
    plt.close(fig)


# ── New multi-output functions ──────────────────────────────────────────────────

def plot_output_bits_comparison(
    ob_results: dict,
    cipher_name: str,
    model_name: str,
    save: bool = True,
) -> None:
    """
    Plot accuracy and Hamming distance vs rounds, one curve per output_bits value.

    Args:
        ob_results : {output_bits: {rounds:[...], accuracy:[...], hamming:[...]}}
        cipher_name: e.g. "GIFT"
        model_name : e.g. "MLP"
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for ob, data in sorted(ob_results.items()):
        col = _OB_COLORS.get(ob, "gray")
        mrk = _OB_MARKERS.get(ob, "x")
        lbl = f"{ob}-bit output"
        ax1.plot(data["rounds"], data["accuracy"],
                 color=col, marker=mrk, linewidth=2, markersize=7, label=lbl)
        ax2.plot(data["rounds"], data["hamming"],
                 color=col, marker=mrk, linewidth=2, markersize=7, label=lbl)

    ax1.axhline(0.50, color="red",    linestyle="--", alpha=0.6, label="Random (50%)")
    ax1.axhline(0.52, color="orange", linestyle=":",  alpha=0.6, label="Threshold (52%)")
    ax1.set_xlabel("Rounds"); ax1.set_ylabel("Bit Accuracy")
    ax1.set_title(f"{cipher_name} | {model_name}: Accuracy vs Rounds")
    ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3); ax1.set_ylim(0.44, 1.05)

    ax2.set_xlabel("Rounds"); ax2.set_ylabel("Mean Hamming Distance (bits)")
    ax2.set_title(f"{cipher_name} | {model_name}: Hamming vs Rounds")
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)

    plt.suptitle(f"{cipher_name} | {model_name} — Partial Output Prediction",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        fp = PLOT_DIR / f"{cipher_name}_{model_name}_accuracy_outputs.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        print(f"  [plot] Saved: {fp.name}")
    plt.close(fig)


def plot_output_bits_heatmap(
    ob_results: dict,
    cipher_name: str,
    model_name: str,
    save: bool = True,
) -> None:
    """
    Heatmap: rows = output_bits sizes, cols = rounds, values = accuracy.
    Clearly shows how partial prediction stays learnable for more rounds.

    Args:
        ob_results : {output_bits: {rounds:[...], accuracy:[...]}}
    """
    ob_list    = sorted(ob_results.keys(), reverse=True)   # 64 -> 8 top-to-bottom
    all_rounds = sorted({r for ob in ob_results.values() for r in ob["rounds"]})

    data = np.full((len(ob_list), len(all_rounds)), np.nan)
    for i, ob in enumerate(ob_list):
        for j, r in enumerate(all_rounds):
            if r in ob_results[ob]["rounds"]:
                idx = ob_results[ob]["rounds"].index(r)
                data[i, j] = ob_results[ob]["accuracy"][idx]

    fig, ax = plt.subplots(
        figsize=(max(8, len(all_rounds) * 1.0), max(4, len(ob_list) * 0.9)))
    im = ax.imshow(data, vmin=0.49, vmax=1.0, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(all_rounds)))
    ax.set_xticklabels([f"r={r}" for r in all_rounds], fontsize=10)
    ax.set_yticks(range(len(ob_list)))
    ax.set_yticklabels([f"{ob}-bit" for ob in ob_list], fontsize=10)
    ax.set_xlabel("Rounds", fontsize=11)
    ax.set_ylabel("Output Bits Predicted", fontsize=11)
    ax.set_title(f"{cipher_name} | {model_name}: Accuracy (Rounds x Output Size)",
                 fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Bit Accuracy", shrink=0.85)
    for i in range(len(ob_list)):
        for j in range(len(all_rounds)):
            if not np.isnan(data[i, j]):
                txt_col = "white" if data[i, j] < 0.55 else "black"
                ax.text(j, i, f"{data[i,j]:.3f}",
                        ha="center", va="center", fontsize=9,
                        fontweight="bold", color=txt_col)
    plt.tight_layout()
    if save:
        fp = PLOT_DIR / f"{cipher_name}_{model_name}_output_heatmap.png"
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        print(f"  [plot] Saved: {fp.name}")
    plt.close(fig)


# ── Task 1: Max learnable rounds heatmap ───────────────────────────────────────

def plot_max_rounds_heatmap(
    max_rounds_data: dict,
    cipher_name: str,
    save: bool = True,
) -> None:
    """
    Heatmap: rows=models, cols=output_bits, value=max learnable round.

    Args:
        max_rounds_data : {model_name: {output_bits: max_round_int}}
        cipher_name     : e.g. "GIFT"
    """
    models   = list(max_rounds_data.keys())
    ob_list  = sorted({ob for m in max_rounds_data.values() for ob in m}, reverse=True)
    data     = np.full((len(models), len(ob_list)), np.nan)

    for i, m in enumerate(models):
        for j, ob in enumerate(ob_list):
            if ob in max_rounds_data[m]:
                data[i, j] = max_rounds_data[m][ob]

    vmax = max(1, int(np.nanmax(data))) if not np.all(np.isnan(data)) else 1
    fig, ax = plt.subplots(figsize=(max(6, len(ob_list) * 1.4), max(3, len(models) * 0.9)))
    im = ax.imshow(data, vmin=0, vmax=vmax, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(ob_list)))
    ax.set_xticklabels(["{}-bit".format(ob) for ob in ob_list], fontsize=11)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=10)
    ax.set_xlabel("Output Bits Predicted", fontsize=11)
    ax.set_ylabel("Model", fontsize=11)
    ax.set_title("{}: Max Learnable Rounds (Model x Output Bits)".format(cipher_name),
                 fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Max Learnable Round", shrink=0.85)
    for i in range(len(models)):
        for j in range(len(ob_list)):
            if not np.isnan(data[i, j]):
                ax.text(j, i, str(int(data[i, j])),
                        ha="center", va="center", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        fp = PLOT_DIR / "{}_max_rounds_heatmap.png".format(cipher_name)
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        print("  [plot] Saved: {}".format(fp.name))
    plt.close(fig)


# ── Task 2: Output bits vs max learnable rounds ────────────────────────────────

def plot_output_bits_vs_max_rounds(
    ob_max_rounds: dict,
    cipher_name: str,
    model_name: str,
    save: bool = True,
) -> None:
    """
    Line plot: x=output_bits, y=max learnable rounds.
    Clearly shows that fewer output bits => more rounds learnable.

    Args:
        ob_max_rounds : {output_bits: max_round_int}
    """
    ob_list   = sorted(ob_max_rounds.keys())
    max_vals  = [ob_max_rounds[ob] for ob in ob_list]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ob_list, max_vals, marker="o", linewidth=2.5, markersize=10,
            color="#1565C0", label=model_name)
    for ob, mv in zip(ob_list, max_vals):
        ax.annotate(str(mv), (ob, mv), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=11, fontweight="bold")
    ax.set_xlabel("Output Bits Predicted", fontsize=12)
    ax.set_ylabel("Max Learnable Rounds", fontsize=12)
    ax.set_title("{} | {}: Learnability vs Output Size".format(cipher_name, model_name),
                 fontsize=13, fontweight="bold")
    ax.set_xticks(ob_list)
    ax.set_xticklabels(["{}-bit".format(ob) for ob in ob_list])
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=10)
    plt.tight_layout()
    if save:
        fp = PLOT_DIR / "{}_{}_output_bits_vs_max_rounds.png".format(cipher_name, model_name)
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        print("  [plot] Saved: {}".format(fp.name))
    plt.close(fig)


# ── Task 4: Cross-key generalisation gap ──────────────────────────────────────

def plot_generalization_gap(
    same_key_results: dict,
    cross_key_results: dict,
    cipher_name: str,
    model_name: str,
    output_bits: int = 64,
    save: bool = True,
) -> None:
    """
    Bar chart + line overlay showing accuracy gap between same-key and cross-key.

    Args:
        same_key_results  : {"rounds": [...], "accuracy": [...]}
        cross_key_results : {"rounds": [...], "accuracy": [...]}
    """
    rounds_sk  = same_key_results["rounds"]
    acc_sk     = same_key_results["accuracy"]
    rounds_ck  = cross_key_results["rounds"]
    acc_ck     = cross_key_results["accuracy"]

    # Align on common rounds
    common = sorted(set(rounds_sk) & set(rounds_ck))
    acc_sk_a  = [acc_sk[rounds_sk.index(r)]  for r in common]
    acc_ck_a  = [acc_ck[rounds_ck.index(r)]  for r in common]
    gap        = [sk - ck for sk, ck in zip(acc_sk_a, acc_ck_a)]

    x   = np.arange(len(common))
    w   = 0.32
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: grouped bars
    ax1.bar(x - w/2, acc_sk_a, w, label="Same key",   color="#1565C0", alpha=0.85)
    ax1.bar(x + w/2, acc_ck_a, w, label="Cross key",  color="#E65100", alpha=0.85)
    ax1.axhline(0.5,  color="red",    linestyle="--", alpha=0.6, linewidth=1.2)
    ax1.axhline(0.52, color="orange", linestyle=":",  alpha=0.6, linewidth=1.2)
    ax1.set_xticks(x); ax1.set_xticklabels(["r={}".format(r) for r in common])
    ax1.set_xlabel("Rounds"); ax1.set_ylabel("Bit Accuracy")
    ax1.set_title("Same-Key vs Cross-Key Accuracy")
    ax1.legend(); ax1.grid(True, axis="y", alpha=0.3)
    ax1.set_ylim(0.44, 1.05)

    # Right: gap line
    ax2.fill_between(common, 0, gap, alpha=0.25, color="#7B1FA2")
    ax2.plot(common, gap, marker="o", linewidth=2.2, color="#7B1FA2", label="Gap")
    ax2.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax2.set_xlabel("Rounds"); ax2.set_ylabel("Accuracy Gap (same - cross)")
    ax2.set_title("Generalisation Gap")
    ax2.grid(True, alpha=0.3); ax2.legend()

    plt.suptitle("{} | {} | {}b: Cross-Key Generalisation".format(
        cipher_name, model_name, output_bits),
        fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        fp = PLOT_DIR / "{}_{}_ob{}_generalization_gap.png".format(
            cipher_name, model_name, output_bits)
        fig.savefig(fp, dpi=150, bbox_inches="tight")
        print("  [plot] Saved: {}".format(fp.name))
    plt.close(fig)
