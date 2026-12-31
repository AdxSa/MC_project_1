import ast
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd

from simulation_run.config import PLOTS_DIR, TABLES_DIR


# Consistent color and marker styling per estimator across all plots
METHOD_STYLES = {
    "CMC": {"color": "#4C566A", "marker": "o", "label": "CMC"},
    "Antithetic": {"color": "#2E86AB", "marker": "s", "label": "Antithetic"},
    "CV_B1": {"color": "#2CA02C", "marker": "^", "label": "CV (B(1))"},
    "CV_BS": {"color": "#9467BD", "marker": "D", "label": "CV (Vanilla BS)"},
    "Stratified": {"color": "#E67E22", "marker": "v", "label": "Stratified (Prop.)"},
    "Stratified_optimal": {"color": "#D62728", "marker": "P", "label": "Stratified (Neyman)"},
}


def _get_style(method):
    return METHOD_STYLES.get(method, {"color": "#333333", "marker": "o", "label": method})


def _load_df(data):
    """Accept either a pandas DataFrame or a path to a CSV file."""
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.read_csv(data)


def _save_fig(fig, output_path):
    """Save figure at 300 DPI, close it, and print confirmation."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot saved] {out}")
    return out


def _format_barrier(barrier):
    return "C = inf" if not np.isfinite(barrier) else f"C = {barrier:g}"


def _add_global_legend(fig, handles, labels, ncol=None, top_margin=1.0):
    """Place one static, centered horizontal legend below all subplots."""
    # Deduplicate while preserving order
    unique = {}
    for h, lbl in zip(handles, labels):
        if lbl not in unique:
            unique[lbl] = h
    if not unique:
        return
    if ncol is None:
        ncol = min(len(unique), 4)
    fig.tight_layout(rect=[0.0, 0.08, 1.0, top_margin])
    fig.legend(
        list(unique.values()),
        list(unique.keys()),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=ncol,
        frameon=True,
        fontsize=9,
    )


def plot_ci_comparison(data, output_path, title="Estimator Comparison (95% CI)", show_title=False):
    """Plot point estimates and 95% CI error bars per method, grouped by barrier."""
    df = _load_df(data)
    barriers = df["barrier"].unique()
    n_panels = len(barriers)

    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.8), squeeze=False)
    legend_handles, legend_labels = [], []

    for ax, barrier in zip(axes[0], barriers):
        sub = df[df["barrier"] == barrier] if np.isfinite(barrier) else df[~np.isfinite(df["barrier"])]
        x = np.arange(len(sub))

        for i, row in enumerate(sub.itertuples(index=False)):
            style = _get_style(row.method)
            ax.errorbar(
                x[i],
                row.price,
                yerr=[[row.price - row.ci_low], [row.ci_high - row.price]],
                fmt=style["marker"],
                color=style["color"],
                ecolor=style["color"],
                capsize=5,
                markersize=7,
                linewidth=1.8,
            )

        if "exact_price" in sub.columns and sub["exact_price"].notna().any():
            exact = sub["exact_price"].dropna().iloc[0]
            line = ax.axhline(exact, color="black", linestyle="--", linewidth=1.3, label="Exact Analytical Price")
            legend_handles.append(line)
            legend_labels.append("Exact Analytical Price")
            # Static label for exact numeric value in top-right corner of panel
            ax.text(
                0.98, 0.95, f"Exact = {exact:.4f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="gray", alpha=0.85),
            )

        ax.set_xticks(x)
        ax.set_xticklabels([_get_style(m)["label"] for m in sub["method"]], rotation=20, ha="right")
        y_label = f"Option Price ({_format_barrier(barrier)})" if n_panels > 1 else "Option Price"
        ax.set_ylabel(y_label)
        if show_title:
            ax.set_title(_format_barrier(barrier))
        ax.grid(True, linestyle=":", alpha=0.6)

    top_margin = 0.93 if (show_title and title) else 1.0
    if show_title and title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    if legend_handles:
        _add_global_legend(fig, legend_handles, legend_labels, ncol=1, top_margin=top_margin)
    else:
        fig.tight_layout(rect=[0.0, 0.0, 1.0, top_margin])

    return _save_fig(fig, output_path)


def plot_replications_boxplot(data, output_path, title="Estimator Distribution Across Replications", show_title=False):
    """Plot a boxplot of estimator prices across independent replications."""
    df = _load_df(data)
    methods = list(dict.fromkeys(df["method"]))
    groups = [df.loc[df["method"] == m, "price"].values for m in methods]
    labels = [_get_style(m)["label"] for m in methods]

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    bp = ax.boxplot(groups, tick_labels=labels, patch_artist=True, showmeans=True)

    for patch, method in zip(bp["boxes"], methods):
        patch.set_facecolor(_get_style(method)["color"])
        patch.set_alpha(0.45)

    legend_handles, legend_labels = [], []
    if "exact_price" in df.columns and df["exact_price"].notna().any():
        exact = df["exact_price"].dropna().iloc[0]
        line = ax.axhline(exact, color="black", linestyle="--", linewidth=1.4, label=f"Exact Analytical Price ({exact:.4f})")
        legend_handles.append(line)
        legend_labels.append(f"Exact Analytical Price ({exact:.4f})")

    ax.set_ylabel("Estimated Option Price")
    if show_title and title:
        ax.set_title(title, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=18)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    if legend_handles:
        _add_global_legend(fig, legend_handles, legend_labels, ncol=1)
    else:
        fig.tight_layout()

    return _save_fig(fig, output_path)


def plot_convergence_and_efficiency(data, output_path, title="Convergence & Efficiency vs. N", show_title=False):
    """Two-panel plot: (1) std_error vs. N (log-log), (2) runtime * variance vs. N."""
    df = _load_df(data)
    methods = list(dict.fromkeys(df["method"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.0))

    for method in methods:
        sub = df[df["method"] == method].sort_values("N")
        style = _get_style(method)
        ax1.plot(
            sub["N"], sub["std_error"],
            marker=style["marker"], color=style["color"], label=style["label"], linewidth=1.8,
        )
        ax2.plot(
            sub["N"], sub["time_x_variance"],
            marker=style["marker"], color=style["color"], label=style["label"], linewidth=1.8,
        )

    # Reference O(1 / sqrt(N)) guide line anchored at CMC's first point
    cmc_sub = df[df["method"] == "CMC"].sort_values("N")
    if not cmc_sub.empty:
        N_vals = cmc_sub["N"].values
        ref_se = cmc_sub["std_error"].iloc[0] * np.sqrt(N_vals[0] / N_vals)
        ax1.plot(N_vals, ref_se, color="black", linestyle="--", alpha=0.6, label=r"$O(N^{-1/2})$ ref.")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0), numticks=12))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("Number of Simulations (N)")
    ax1.set_ylabel("Standard Error (SE, log scale)")
    if show_title:
        ax1.set_title("Standard Error Decay (log-log)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)

    def _sci_fmt(y, _):
        if y <= 0:
            return ""
        exp = int(np.floor(np.log10(y)))
        mant = y / (10 ** exp)
        if np.isclose(mant, 1.0):
            return rf"$10^{{{exp}}}$"
        return rf"${mant:g}\times 10^{{{exp}}}$"

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0), numticks=12))
    ax2.yaxis.set_major_formatter(FuncFormatter(_sci_fmt))
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("Number of Simulations (N)")
    ax2.set_ylabel("Runtime × Variance (log scale)")
    if show_title:
        ax2.set_title("Work-Normalized Efficiency (lower = better)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)

    top_margin = 0.93 if (show_title and title) else 1.0
    if show_title and title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    _add_global_legend(fig, handles, labels, ncol=min(len(labels), 4), top_margin=top_margin)
    return _save_fig(fig, output_path)


def plot_strata_sensitivity(data, output_path, title="Stratified Sampling: Effect of m and Pilot Ratio", show_title=False):
    """Plot VRF and Runtime × Variance vs. strata count m for proportional & Neyman."""
    df = _load_df(data)
    barriers = df["barrier"].unique()

    fig, axes = plt.subplots(len(barriers), 2, figsize=(12, 4.4 * len(barriers)), squeeze=False)
    all_handles, all_labels = [], []

    for row_idx, barrier in enumerate(barriers):
        sub = df[df["barrier"] == barrier] if np.isfinite(barrier) else df[~np.isfinite(df["barrier"])]
        ax_vrf, ax_eff = axes[row_idx]

        # Proportional stratified
        prop = sub[sub["method"] == "Stratified"].sort_values("m")
        if not prop.empty:
            style = _get_style("Stratified")
            ax_vrf.plot(prop["m"], prop["vrf"], marker=style["marker"], color=style["color"], label="Proportional", linewidth=1.8)
            ax_eff.plot(prop["m"], prop["time_x_variance"], marker=style["marker"], color=style["color"], label="Proportional", linewidth=1.8)

        # Optimal (Neyman) per pilot_ratio
        opt = sub[sub["method"] == "Stratified_optimal"]
        pilot_colors = ["#D62728", "#8B0000", "#FF6F61", "#C71585"]
        for p_idx, p_ratio in enumerate(sorted(opt["pilot_ratio"].dropna().unique())):
            p_sub = opt[opt["pilot_ratio"] == p_ratio].sort_values("m")
            c = pilot_colors[p_idx % len(pilot_colors)]
            lbl = f"Neyman (pilot={int(round(p_ratio * 100))}%)"
            ax_vrf.plot(p_sub["m"], p_sub["vrf"], marker="P", color=c, label=lbl, linewidth=1.8)
            ax_eff.plot(p_sub["m"], p_sub["time_x_variance"], marker="P", color=c, label=lbl, linewidth=1.8)

        # CMC horizontal baseline
        cmc = sub[sub["method"] == "CMC"]
        if not cmc.empty:
            ax_vrf.axhline(1.0, color="#4C566A", linestyle="--", linewidth=1.2, label="CMC baseline")
            ax_eff.axhline(cmc["time_x_variance"].iloc[0], color="#4C566A", linestyle="--", linewidth=1.2, label="CMC baseline")

        b_suffix = f" ({_format_barrier(barrier)})" if len(barriers) > 1 else ""
        ax_vrf.set_xlabel("Number of Strata (m)")
        ax_vrf.set_ylabel(f"VRF{b_suffix}")
        if show_title:
            ax_vrf.set_title(f"VRF vs. m ({_format_barrier(barrier)})")
        ax_vrf.grid(True, linestyle=":", alpha=0.6)

        ax_eff.set_xlabel("Number of Strata (m)")
        ax_eff.set_ylabel(f"Runtime × Variance (s){b_suffix}")
        if show_title:
            ax_eff.set_title(f"Efficiency vs. m ({_format_barrier(barrier)})")
        ax_eff.grid(True, linestyle=":", alpha=0.6)

        if row_idx == 0:
            h, l = ax_vrf.get_legend_handles_labels()
            all_handles.extend(h)
            all_labels.extend(l)

    top_margin = 0.94 if (show_title and title) else 1.0
    if show_title and title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    _add_global_legend(fig, all_handles, all_labels, ncol=min(len(all_labels), 5), top_margin=top_margin)
    return _save_fig(fig, output_path)


def plot_neyman_allocation(data, output_path, title="Neyman Optimal Sample Allocation Across Rings", target_m=10, target_pilot_ratio=0.1, show_title=False):
    """Bar chart comparing Neyman sample allocation per ring against proportional N / m."""
    df = _load_df(data)
    opt = df[(df["method"] == "Stratified_optimal") & (df["m"] == target_m)]
    if "pilot_ratio" in opt.columns and opt["pilot_ratio"].notna().any():
        opt = opt[np.isclose(opt["pilot_ratio"], target_pilot_ratio)]

    if opt.empty:
        print(f"[Skip] No Stratified_optimal rows found for m={target_m}, pilot_ratio={target_pilot_ratio}.")
        return None

    barriers = opt["barrier"].unique()
    n_panels = len(barriers)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.8 * n_panels, 4.6), squeeze=False)
    legend_handles, legend_labels = [], []

    for idx, (ax, barrier) in enumerate(zip(axes[0], barriers)):
        sub = opt[opt["barrier"] == barrier] if np.isfinite(barrier) else opt[~np.isfinite(opt["barrier"])]
        row = sub.iloc[0]
        raw_counts = row["stratum_counts"]
        counts = ast.literal_eval(raw_counts) if isinstance(raw_counts, str) else list(raw_counts)
        N = row["N"]

        rings = np.arange(1, len(counts) + 1)
        ax.bar(rings, counts, color="#D62728", alpha=0.75, edgecolor="black", label="Neyman Allocation")
        ax.axhline(N / len(counts), color="#E67E22", linestyle="--", linewidth=1.6, label=f"Proportional ({N // len(counts)})")

        ax.set_xticks(rings)
        ax.set_xlabel("Ring Index (inner → outer)")
        y_label = f"Allocated Paths ($N_i$) — {_format_barrier(barrier)}" if n_panels > 1 else "Allocated Paths ($N_i$)"
        ax.set_ylabel(y_label)
        if show_title:
            ax.set_title(f"{_format_barrier(barrier)} (m={target_m})")
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)

        if idx == 0:
            h, l = ax.get_legend_handles_labels()
            legend_handles.extend(h)
            legend_labels.extend(l)

    top_margin = 0.92 if (show_title and title) else 1.0
    if show_title and title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    _add_global_legend(fig, legend_handles, legend_labels, ncol=2, top_margin=top_margin)
    return _save_fig(fig, output_path)


def plot_barrier_steps_study(data, output_path, title="Discrete Barrier Up-and-Out Call: Effect of Time Steps n", show_title=False):
    """Two-panel plot per barrier: (1) Price vs. n with 95% CI, (2) VRF vs. n."""
    df = _load_df(data)
    barriers = df["barrier"].unique()
    methods = list(dict.fromkeys(df["method"]))

    fig, axes = plt.subplots(len(barriers), 2, figsize=(12, 4.4 * len(barriers)), squeeze=False)
    all_handles, all_labels = [], []

    for row_idx, barrier in enumerate(barriers):
        sub = df[df["barrier"] == barrier] if np.isfinite(barrier) else df[~np.isfinite(df["barrier"])]
        ax_price, ax_vrf = axes[row_idx]

        for method in methods:
            m_sub = sub[sub["method"] == method].sort_values("n")
            style = _get_style(method)
            yerr = np.vstack([
                m_sub["price"].values - m_sub["ci_low"].values,
                m_sub["ci_high"].values - m_sub["price"].values,
            ])
            ax_price.errorbar(
                m_sub["n"], m_sub["price"], yerr=yerr,
                marker=style["marker"], color=style["color"], label=style["label"],
                capsize=4, linewidth=1.6,
            )
            if "vrf" in m_sub.columns:
                ax_vrf.plot(
                    m_sub["n"], m_sub["vrf"],
                    marker=style["marker"], color=style["color"], label=style["label"],
                    linewidth=1.6,
                )

        b_suffix = f" ({_format_barrier(barrier)})" if len(barriers) > 1 else ""
        ax_price.set_xlabel("Monitoring Steps (n)")
        ax_price.set_ylabel(f"Option Price{b_suffix}")
        if show_title:
            ax_price.set_title(f"Price vs. n ({_format_barrier(barrier)})")
        ax_price.grid(True, linestyle=":", alpha=0.6)

        ax_vrf.axhline(1.0, color="#4C566A", linestyle="--", linewidth=1.1)
        ax_vrf.set_xlabel("Monitoring Steps (n)")
        ax_vrf.set_ylabel(f"VRF{b_suffix}")
        if show_title:
            ax_vrf.set_title(f"VRF vs. n ({_format_barrier(barrier)})")
        ax_vrf.grid(True, linestyle=":", alpha=0.6)

        if row_idx == 0:
            h, l = ax_vrf.get_legend_handles_labels()
            all_handles.extend(h)
            all_labels.extend(l)

    top_margin = 0.94 if (show_title and title) else 1.0
    if show_title and title:
        fig.suptitle(title, fontsize=12, fontweight="bold")

    _add_global_legend(fig, all_handles, all_labels, ncol=min(len(all_labels), 4), top_margin=top_margin)
    return _save_fig(fig, output_path)


def generate_all_plots(tables_dir=TABLES_DIR, plots_dir=PLOTS_DIR, show_title=False):
    """Generate all report figures from any available CSV tables in `tables_dir`."""
    tables_dir = Path(tables_dir)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_jobs = [
        ("no_barrier_study.csv", plot_ci_comparison, "ci_no_barrier.png",
         {"title": "European Call (n=1, C=inf): 95% CI vs. Exact Black-Scholes"}),
        ("replications_no_barrier.csv", plot_replications_boxplot, "boxplot_no_barrier.png",
         {"title": "European Call (n=1, C=inf): Distribution Across 30 Replications"}),
        ("convergence_no_barrier.csv", plot_convergence_and_efficiency, "convergence_no_barrier.png",
         {"title": "European Call (n=1, C=inf): Convergence & Efficiency vs. N"}),
        ("strata_no_barrier.csv", plot_strata_sensitivity, "strata_sensitivity_no_barrier.png",
         {"title": "European Call (n=1, C=inf): Strata Count m & Pilot Ratio"}),
        ("strata_no_barrier.csv", plot_neyman_allocation, "neyman_allocation_no_barrier.png",
         {"title": "European Call (n=1, C=inf): Neyman Allocation Across Rings"}),
        ("n1_barrier_study.csv", plot_ci_comparison, "ci_n1_barrier.png",
         {"title": "Discrete Barrier Call (n=1): 95% CI vs. Replicating Portfolio"}),
        ("n1_barrier_study.csv", plot_neyman_allocation, "neyman_allocation_n1_barrier.png",
         {"title": "Discrete Barrier Call (n=1): Neyman Allocation Across Rings"}),
        ("replications_n1_barrier.csv", plot_replications_boxplot, "boxplot_n1_barrier.png",
         {"title": "Discrete Barrier Call (n=1, C=150): Distribution Across 30 Replications"}),
        ("convergence_n1_barrier.csv", plot_convergence_and_efficiency, "convergence_n1_barrier.png",
         {"title": "Discrete Barrier Call (n=1, C=150): Convergence & Efficiency vs. N"}),
        ("barrier_study.csv", plot_barrier_steps_study, "barrier_steps_study.png",
         {"title": "Discrete Barrier Up-and-Out Call: Price & VRF vs. Time Steps n"}),
        ("strata_barrier.csv", plot_strata_sensitivity, "strata_sensitivity_barrier.png",
         {"title": "Discrete Barrier Call (n=10): Strata Count m & Pilot Ratio"}),
        ("strata_barrier.csv", plot_neyman_allocation, "neyman_allocation_barrier.png",
         {"title": "Discrete Barrier Call (n=10): Neyman Allocation Across Rings"}),
    ]

    for csv_name, plot_fn, png_name, kwargs in plot_jobs:
        csv_path = tables_dir / csv_name
        if not csv_path.exists():
            print(f"[Skip] {csv_path} not found.")
            continue
        plot_fn(csv_path, plots_dir / png_name, show_title=show_title, **kwargs)

    print("[Done] Plot generation completed.")


if __name__ == "__main__":
    generate_all_plots()
