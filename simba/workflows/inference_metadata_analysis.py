"""SIMBA metadata conditioning evaluation and composite publication figure."""

import copy
import os
import sys
from pathlib import Path

import hydra
import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from omegaconf import DictConfig, OmegaConf
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

import simba.core.data.molecule_pairs
import simba.core.data.spectrum
from simba.core.data.datasets.multitask_dataset_builder import MultitaskDataBuilder
from simba.core.training.train_utils import TrainUtils
from simba.workflows.inference import (
    load_inference_data,
    load_model_for_inference,
)
from simba.workflows.inference import (
    run_inference as core_run_inference,
)


for alias in ("simba.molecule_pairs_opt", "simba.molecular_pairs"):
    sys.modules[alias] = simba.core.data.molecule_pairs
for alias in ("simba.spectrum", "simba.spectrum_ext"):
    sys.modules[alias] = simba.core.data.spectrum


DISPLAY_FIELDS = [
    ("adduct", "Adduct"),
    ("ionmode", "Polarity"),
    ("ce_interval", "Collision energy"),
    ("ion_activation", "Activation method"),
    ("ionization_method", "Ionization method"),
]
FEATURE_FLAGS = [
    ("use_adduct", "Adduct"),
    ("use_ion_mode", "Polarity"),
    ("use_ce", "CE"),
    ("use_ion_activation", "Activation"),
    ("use_ion_method", "Ionization"),
]
FIELDS = [f for f, _ in DISPLAY_FIELDS]
ALL_FLAGS = {f for f, _ in FEATURE_FLAGS}
CE_BINS = (0, 10, 20, 30, 40, 60, 100, np.inf)
MISSING = {"Missing", "Missing/unparsed"}
PAPER_DIR = Path("/data/paper_graphs")
BASELINE_MODEL_NAME = "ms2_merged_ref_auto_stratified_baseline"
BASE, META = "Baseline model", "Metadata model"
STYLES = [
    ("mces", BASE, "#9ec5e2", "MCES – Baseline"),
    ("mces", META, "#3478aa", "MCES – Metadata"),
    ("ed", BASE, "#f5d2a3", "ED – Baseline"),
    ("ed", META, "#d68b32", "ED – Metadata"),
]


def set_flags(cfg, active):
    for flag in ALL_FLAGS:
        cfg.model.features[flag] = int(flag in active)


def checkpoint_file(cfg, directory):
    path = Path(directory) / (
        "last.ckpt" if cfg.inference.use_last_model else cfg.checkpoints.best_model_name
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def select_pairs(cfg, ed, mc):
    # Uniformize once, so every variant uses exactly the same ordered pairs.
    if cfg.inference.uniformize_testing:
        n = cfg.data.edit_distance_n_classes - 1
        ed, _ = TrainUtils.uniformise(
            ed,
            number_bins=n,
            return_binned_list=True,
            bin_sim_1=True,
            ordinal_classification=True,
        )
        mc, _ = TrainUtils.uniformise(
            mc, number_bins=n, return_binned_list=True, bin_sim_1=False
        )
    return ed, mc


# Dataset arrays each feature flag controls. The builder leaves them all-zero when the flag
# is off (precursor charge is gated by the polarity flag), so zeroing them on a dataset built
# with every flag on reproduces the per-flag build exactly, without re-preprocessing spectra.
FLAG_ARRAYS = {
    "use_adduct": ("adduct_mass",),
    "use_ion_mode": ("ionmode", "precursor_charge"),
    "use_ce": ("ce",),
    "use_ion_activation": ("ion_activation",),
    "use_ion_method": ("ion_method",),
}
_DATASETS = {}  # id(pairs) -> (pairs, dataset built with all flags on, zero arrays)


def full_dataset(cfg, pairs):
    key = id(pairs)
    if key not in _DATASETS:
        ds = MultitaskDataBuilder.from_molecule_pairs_to_dataset(
            pairs,
            training=False,
            max_num_peaks=int(cfg.model.transformer.context_length),
            **dict.fromkeys(ALL_FLAGS, 1),
        )
        zeros = {
            a: np.zeros_like(getattr(ds, a))
            for attrs in FLAG_ARRAYS.values()
            for a in attrs
        }
        _DATASETS[key] = (
            pairs,
            ds,
            zeros,
        )  # holding pairs keeps id(pairs) from being reused
    return _DATASETS[key][1:]


def make_loader(cfg, pairs):
    base, zeros = full_dataset(cfg, pairs)
    ds = copy.copy(base)
    for flag, attrs in FLAG_ARRAYS.items():
        value = cfg.model.features[flag]
        setattr(ds, flag, value)
        if not value:
            for a in attrs:
                setattr(ds, a, zeros[a])
    workers = int(
        OmegaConf.select(
            cfg, "analysis.num_workers", default=min(8, os.cpu_count() or 1)
        )
    )
    return DataLoader(
        ds,
        batch_size=cfg.inference.batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def ground_truth(dl):
    # Same values the batches carry (float32 per sample), read without iterating the loader.
    data = dl.dataset.data
    return tuple(
        np.asarray(data[k]).astype(np.float32).astype(float).reshape(-1)
        for k in ("ed", "mces")
    )


def safe_value(v):
    s = str(v).strip() if v is not None else ""
    return s if s and s.lower() not in ("nan", "none", "null", "<na>") else "Missing"


def ce_group(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        v = v[0] if len(v) == 1 else None
    try:
        v = float(v)
    except (ValueError, TypeError):
        return "Missing/unparsed"
    for lo, hi in zip(CE_BINS[:-1], CE_BINS[1:]):
        if lo <= v < hi:
            return f"{lo:g}–{hi:g}" if np.isfinite(hi) else f"{lo:g}+"
    return "Missing/unparsed"


def metadata_for_pairs(pairs):
    cache, records = {}, []
    for row in pairs.pair_distances:
        record = {}
        for side in (0, 1):
            idx = int(row[side])
            key = (side, idx)
            if key not in cache:
                p = pairs.get_original_spectrum_from_unique_index(idx, pair=side).params
                cache[key] = {
                    f: ce_group(read_ce(p))
                    if f == "ce_interval"
                    else safe_value(p.get(f))
                    for f in FIELDS
                }
            record.update({f"{f}_{side}": v for f, v in cache[key].items()})
        records.append(record)
    return pd.DataFrame(records, columns=[f"{f}_{s}" for s in (0, 1) for f in FIELDS])


def infer_variant(cfg, model, pairs, label):
    dl_ed, dl_mc = [make_loader(cfg, pairs[t]) for t in ("ed", "mces")]
    pe, pm = core_run_inference(cfg, model, dl_ed, dl_mc)
    ed = (
        np.concatenate([np.asarray(b[0].detach().cpu()) for b in pe])
        .argmax(axis=1)
        .astype(float)
    )
    mc = np.concatenate(
        [np.asarray(b[1].detach().cpu()).reshape(-1) for b in pm]
    ).astype(float)
    ye, _ = ground_truth(dl_ed)
    _, ym = ground_truth(dl_mc)
    if not cfg.data.use_tanimoto:
        scale = float(cfg.data.mces20_max_value)
        ym, mc = scale * (1 - ym), scale * (1 - mc)
    result = {}
    for task, y, p in [("ed", ye, ed), ("mces", ym, mc)]:
        if len(y) != len(p) or len(y) != len(pairs[task].pair_distances):
            raise ValueError(f"{label}: {task} pair/prediction length mismatch")
        result[task] = {"true": y, "pred": p}
    print(f"Finished {label}", flush=True)
    return result


def metrics(y, p, task):
    n = len(y)
    return {
        "n_pairs": n,
        "mae": float(np.mean(np.abs(y - p))) if n else np.nan,
        "spearman": float(spearmanr(y, p).statistic)
        if n > 1 and np.unique(y).size > 1 and np.unique(p).size > 1
        else np.nan,
        "accuracy": float(np.mean(y == p)) if n and task == "ed" else np.nan,
    }


def shared_masks(results, reference):
    masks = {}
    for task in ("mces", "ed"):
        y = reference[task]["true"]
        mask = np.isfinite(y)
        for result in results:
            if not np.array_equal(y, result[task]["true"], equal_nan=True):
                raise ValueError(f"{task}: ground truth/order differs")
            mask &= np.isfinite(result[task]["pred"])
        if not mask.any():
            raise ValueError(f"No shared finite {task} pairs")
        masks[task] = mask
    return masks


def summarize(result, masks):
    return {
        t: metrics(result[t]["true"][masks[t]], result[t]["pred"][masks[t]], t)
        for t in ("mces", "ed")
    }


def compare_strata(models, meta, masks, min_pairs):
    rows = []
    for task in ("mces", "ed"):
        for field in FIELDS:
            a, b = meta[task][f"{field}_0"], meta[task][f"{field}_1"]
            same = (a == b) & ~a.isin(MISSING)
            for value in sorted(a[same].unique()):
                mask = masks[task] & (same & (a == value)).to_numpy()
                if mask.sum() < min_pairs:
                    continue
                for name, res in models.items():
                    rows.append(
                        dict(
                            model=name,
                            task=task,
                            field=field,
                            regime=value,
                            pair_rule="both spectra same category",
                            **metrics(
                                res[task]["true"][mask], res[task]["pred"][mask], task
                            ),
                        )
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "task",
            "field",
            "regime",
            "pair_rule",
            "n_pairs",
            "mae",
            "spearman",
            "accuracy",
        ],
    )


def common_regime(models, meta, masks):
    rows = []
    for task in ("mces", "ed"):
        a, b = meta[task]["adduct_0"], meta[task]["adduct_1"]
        mask = masks[task] & ((a == "[M+H]+") & (b == "[M+H]+")).to_numpy()
        for name, res in models.items():
            rows.append(
                dict(
                    model=name,
                    task=task,
                    **metrics(res[task]["true"][mask], res[task]["pred"][mask], task),
                )
            )
    df = pd.DataFrame(rows)
    pivot = df.pivot(index="task", columns="model", values="mae")
    df["mae_improvement"] = df.task.map(pivot[BASE] - pivot[META])
    return df


def regime_sort(field, value):
    if field == "ce_interval":
        try:
            return (0, float(str(value).split("–")[0].rstrip("+")))
        except ValueError:
            pass
    return (1, str(value))


def tidy_summary(models, masks):
    return pd.DataFrame(
        [
            dict(model=name, task=t, **m)
            for name, res in models.items()
            for t, m in summarize(res, masks).items()
        ]
    )


def style_axis(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, alpha=0.18)
    ax.set_axisbelow(True)


def panel_title(ax, letter, title):
    ax.set_title(
        f"{letter}  {title}", loc="left", fontweight="bold", fontsize=11, pad=10
    )


def plot_two_tasks(ax, df, letter, title, ylim):
    p = df.pivot(index="task", columns="model", values="mae")
    for i, (task, model, color, _) in enumerate(STYLES):
        v = p.loc[task, model] if task in p.index and model in p.columns else np.nan
        x = (i // 2) + (i % 2 - 0.5) * 0.32
        if np.isfinite(v):
            bar = ax.bar(x, v, width=0.30, color=color)
            ax.bar_label(bar, fmt="%.2f", padding=3, fontsize=8)
        else:
            ax.text(x, 0.02 * ylim, "NA", ha="center", fontsize=8)
    ax.set_xticks([0, 1], ["MCES", "ED"])
    ax.set_ylabel("MAE")
    ax.set_ylim(0, ylim)
    panel_title(ax, letter, title)
    style_axis(ax)


def plot_strata(ax, df):
    y = 0
    ticks = []
    labels = []
    headers = []
    separators = []
    for field, title in DISPLAY_FIELDS:
        sub = df[df.field == field]
        headers.append((y, title))
        y += 0.75
        if sub.empty:
            ticks.append(y)
            labels.append("No eligible pairs")
            y += 1
        else:
            p = sub.pivot(index="regime", columns=["task", "model"], values="mae")
            for regime in sorted(p.index, key=lambda v: regime_sort(field, v)):
                ticks.append(y)
                labels.append(regime)
                for i, (task, model, color, _) in enumerate(STYLES):
                    v = (
                        p.loc[regime, (task, model)]
                        if (task, model) in p.columns
                        else np.nan
                    )
                    if np.isfinite(v):
                        bar = ax.barh(y + (i - 1.5) * 0.19, v, height=0.17, color=color)
                        ax.bar_label(bar, fmt="%.2f", padding=3, fontsize=7)
                y += 1
        separators.append(y - 0.35)
        y += 0.35
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.25, -0.6)
    for yy, title in headers:
        ax.text(
            0,
            yy,
            title,
            transform=ax.get_yaxis_transform(),
            fontweight="bold",
            fontsize=9,
            va="center",
        )
    for yy in separators[:-1]:
        ax.axhline(yy, color="0.8", lw=0.6)
    ax.set_xlabel("Mean absolute error (MAE)")
    style_axis(ax, "x")
    panel_title(ax, "b", "Performance stratified by acquisition regime")
    ax.set_xlim(0, max(1, df.mae.max() if not df.empty else 1) * 1.17)


def plot_sensitivity(
    ax, df, letter="d", title="Metadata category sensitivity analysis"
):
    x = np.arange(len(df))
    w = 0.34
    for task, offset, color in [("mces", -w / 2, "#3478aa"), ("ed", w / 2, "#d68b32")]:
        bars = ax.bar(x + offset, df[f"{task}_mae"], w, color=color, label=task.upper())
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xticks(x, df.variant, rotation=20, ha="right")
    ax.set_ylabel("MAE")
    ax.set_ylim(0, max(1, df[["mces_mae", "ed_mae"]].max().max()) * 1.23)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    style_axis(ax)
    panel_title(ax, letter, title)


def save_figure(fig, path):
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_composite(overall, strata, common, sensitivity, output):
    n = max(1, len(strata[["field", "regime"]].drop_duplicates()))
    middle = max(6, 0.48 * n + 2)
    fig = plt.figure(figsize=(12, 3.3 + middle + 3.4), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[3.3, middle, 3.4])
    axa = fig.add_subplot(gs[0, 0])
    axc = fig.add_subplot(gs[0, 1])
    axb = fig.add_subplot(gs[1, :])
    axd = fig.add_subplot(gs[2, :])
    ylim = max(1, pd.concat([overall.mae, common.mae]).max()) * 1.25
    plot_two_tasks(axa, overall, "a", "Global held-out performance", ylim)
    plot_two_tasks(axc, common, "c", "Common-regime preservation", ylim)
    axc.set_xlabel("[M+H]+ → [M+H]+ only")
    delta = common.drop_duplicates("task").set_index("task").mae_improvement
    axc.text(
        0.5,
        0.96,
        f"ΔMAE: MCES {delta.get('mces', np.nan):+.2f} | ED {delta.get('ed', np.nan):+.2f}",
        transform=axc.transAxes,
        ha="center",
        va="top",
        fontsize=9,
    )
    plot_strata(axb, strata)
    plot_sensitivity(axd, sensitivity)
    axa.legend(
        handles=[Patch(facecolor=c, label=lab) for _, _, c, lab in STYLES],
        loc="upper right",
        fontsize=7,
        frameon=False,
    )
    save_figure(fig, output / "metadata_conditioning_performance")


def sensitivity_row(label, res, masks, active):
    row = {"variant": label, **{f: int(f in active) for f in sorted(ALL_FLAGS)}}
    for task, m in summarize(res, masks).items():
        row.update({f"{task}_{k}": v for k, v in m.items()})
    return row


# Matched acquisition robustness analysis.
EXPERIMENTS = [
    ("same_ce", "Same compound: collision energy"),
    ("same_adduct", "Same compound: adduct"),
    ("pair_adduct", "Structural pair: adduct"),
    ("pair_ce", "Structural pair: collision energy"),
]
ROB_COLORS = {BASE: "#e49b47", META: "#3478aa"}


def numeric_ce(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        v = v[0] if len(v) == 1 else None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) and v >= 0 else np.nan


def read_ce(params):
    for key in ("ce", "CE"):
        value = numeric_ce(params.get(key))
        if np.isfinite(value):
            return value
    return np.nan


def robustness_metadata(pairs, cfg):
    # Use full structural identity, never spectrum index or first InChIKey block.
    identity_key = OmegaConf.select(cfg, "analysis.identity_key", default="inchikey")
    ce_unit = OmegaConf.select(cfg, "analysis.ce_unit", default=None)
    unit_key = OmegaConf.select(cfg, "analysis.ce_unit_key", default="ce_unit")
    cache = {}
    rows = []
    for row in pairs.pair_distances:
        sides = []
        for side in (0, 1):
            idx = int(row[side])
            key = (side, idx)
            if key not in cache:
                spec = pairs.get_original_spectrum_from_unique_index(idx, pair=side)
                p = spec.params
                ident = p.get(identity_key)
                if ident is None:
                    ident = getattr(spec, identity_key, None)
                cache[key] = {
                    "identity": safe_value(ident),
                    "adduct": safe_value(p.get("adduct")),
                    "ce": read_ce(p),
                    "unit": safe_value(ce_unit or p.get(unit_key)),
                    "polarity": safe_value(p.get("ionmode")),
                    "activation": safe_value(p.get("ion_activation")),
                    "ionization": safe_value(p.get("ionization_method")),
                }
            sides.append(cache[key])
        # Canonical ordering for distinct molecules; symmetric controls for identical molecules.
        sides.sort(key=lambda s: (s["identity"], s["adduct"], s["ce"]))
        rows.append({f"{k}_{i}": v for i, s in enumerate(sides) for k, v in s.items()})
    df = pd.DataFrame(rows)
    if df.empty or (df[["identity_0", "identity_1"]] == "Missing").all().any():
        raise ValueError(
            f"No molecular identities found using {identity_key!r}; set +analysis.identity_key to the actual full identity field"
        )
    return df


def _spectrum_condition(spec):
    return safe_value(spec.params.get("adduct")), read_ce(spec.params)


def _diverse_subset(indexes, spectra, cap, ce_match, rng, replicates=2):
    """Keep up to `cap` spectra. First take `replicates` spectra from each (adduct, CE bin)
    condition that has them, so matched (same-condition) pairs exist, then add one spectrum
    per remaining condition for diversity, then fill round-robin."""
    indexes = [int(i) for i in indexes]
    if len(indexes) <= cap:
        return sorted(indexes)
    groups = {}
    for i in rng.permutation(indexes):
        adduct, ce = _spectrum_condition(spectra[int(i)])
        groups.setdefault(
            (adduct, np.floor(ce / ce_match) if np.isfinite(ce) else -1), []
        ).append(int(i))
    queues = list(groups.values())
    chosen = []

    def take(q, k):
        while q and k > 0 and len(chosen) < cap:
            chosen.append(q.pop(0))
            k -= 1

    for q in queues:
        if len(q) >= replicates and len(chosen) + replicates <= cap:
            take(q, replicates)
    while len(chosen) < cap:
        for q in queues:
            take(q, 1)
    return sorted(chosen)


def build_matched_pairs(pairs, cfg, task, seed=0):
    """Expand sampled test pairs into every spectrum combination of each molecular relationship.
    The test set holds one spectrum pair per molecule pair, so a relationship is never observed
    under both matched and mismatched acquisition conditions. Here each compound keeps up to
    `matched_max_spectra_per_compound` spectra (diverse in adduct and CE) and every spectrum
    combination becomes its own pair. True ED/MCES depend only on the molecules, so they are
    copied from the source row; identity pairs reuse the values of an existing identity row.
    Only relationships whose spectra can contrast adducts or CE are kept.
    """

    def sel(k, d):
        return OmegaConf.select(cfg, f"analysis.{k}", default=d)

    max_spectra = int(sel("matched_max_spectra_per_compound", 6))
    max_spectra_same = int(sel("matched_max_spectra_same_compound", 16))
    max_rel = int(sel("matched_max_relationships", 3000))
    max_cmp = int(sel("matched_max_compounds", 3000))
    divergent = float(sel("ce_divergent", 20))
    ce_match = float(sel("ce_match", 5))
    rng = np.random.default_rng(seed)
    originals = pairs.original_spectra
    rows = pairs.pair_distances
    extra = pairs.extra_distances
    cache = {}

    def compound(u, cap=max_spectra, replicates=1):
        # Structural relationships: one spectrum per condition first (adduct/CE diversity).
        # Same-compound sets: replicate pairs first, so matched (same-condition) pairs exist.
        if (u, cap) not in cache:
            idx = _diverse_subset(
                pairs.df_smiles.loc[u, "indexes"],
                originals,
                cap,
                ce_match,
                rng,
                replicates=replicates,
            )
            conds = [_spectrum_condition(originals[i]) for i in idx]
            ces = [c for _, c in conds if np.isfinite(c)]
            cache[(u, cap)] = (
                idx,
                {a for a, _ in conds if a not in MISSING},
                min(ces) if ces else np.nan,
                max(ces) if ces else np.nan,
            )
        return cache[(u, cap)]

    jobs = []  # (source row giving the true distances, [(original_a, original_b), ...])
    # Structural relationships: all spectrum combinations of both compounds.
    n_rel = 0
    for r in rng.permutation(np.flatnonzero(rows[:, 0] != rows[:, 1])):
        if n_rel >= max_rel:
            break
        si, ai, lo_i, hi_i = compound(int(rows[r, 0]))
        sj, aj, lo_j, hi_j = compound(int(rows[r, 1]))
        adduct_contrast = bool(ai & aj) and len(ai | aj) > 1
        ce_contrast = np.fmax(hi_i - lo_j, hi_j - lo_i) >= divergent
        if not (adduct_contrast or ce_contrast):
            continue
        jobs.append((r, [(a, b) for a in si for b in sj]))
        n_rel += 1

    # Same-compound relationships: all spectrum pairs within one compound (true distance 0).
    # Template row for true distance 0: some identity rows carry NaN (e.g. ED), so require finite values.
    def finite(r):
        vals = np.asarray(rows[r, 2:], dtype=float)
        if extra is not None:
            vals = np.append(vals, np.asarray(extra[r], dtype=float).ravel())
        return bool(np.isfinite(vals).all())

    identity_rows = [
        int(r) for r in np.flatnonzero(rows[:, 0] == rows[:, 1]) if finite(r)
    ]
    n_cmp = 0
    if identity_rows:
        template = identity_rows[0]
        for u in rng.permutation(pairs.df_smiles.index.to_numpy()):
            if n_cmp >= max_cmp:
                break
            if len(pairs.df_smiles.loc[u, "indexes"]) < 2:
                continue
            s, adducts, lo, hi = compound(u, max_spectra_same, replicates=2)
            if len(s) < 2 or not (len(adducts) > 1 or hi - lo >= divergent):
                continue
            jobs.append(
                (
                    template,
                    [(s[a], s[b]) for a in range(len(s)) for b in range(a + 1, len(s))],
                )
            )
            n_cmp += 1
    else:
        print(
            f"[Matched sets {task}] no identity rows with finite true distances; same-compound experiments will be empty",
            flush=True,
        )
    if not jobs:
        raise ValueError(
            f"[Matched sets {task}] no relationships with contrasting acquisition conditions"
        )
    used = sorted({k for _, prs in jobs for pr in prs for k in pr})
    remap = {o: n for n, o in enumerate(used)}
    spectra = [originals[o] for o in used]
    df = pd.DataFrame(
        {
            "smiles": [s.params.get("smiles") for s in spectra],
            "indexes": [[n] for n in range(len(spectra))],
        }
    )
    new_rows = [[remap[a], remap[b], *rows[r, 2:]] for r, prs in jobs for a, b in prs]
    new_extra = (
        None
        if extra is None
        else np.asarray([extra[r] for r, prs in jobs for _ in prs])
    )
    print(
        f"[Matched sets {task}] {n_rel:,} structural relationships + {n_cmp:,} compounds "
        f"-> {len(new_rows):,} spectrum pairs over {len(spectra):,} spectra",
        flush=True,
    )
    return simba.core.data.molecule_pairs.MoleculePairsOpt(
        original_spectra=spectra,
        unique_spectra=spectra,
        df_smiles=df,
        pair_distances=np.asarray(new_rows, dtype=rows.dtype),
        extra_distances=new_extra,
    )


def matched_observations(
    meta,
    models,
    masks,
    similar=5.0,
    divergent=20.0,
    ce_match=5.0,
    output=None,
    ce_block_width=10.0,
):
    records = []
    profile = []
    if not (0 <= similar < divergent and ce_match > 0 and ce_block_width > 0):
        raise ValueError("Require 0 <= ce_similar < ce_divergent and ce_match > 0")

    def report(task, stage, count, experiment="all", kind="spectral_pairs"):
        profile.append(
            {
                "task": task,
                "experiment": experiment,
                "stage": stage,
                "count": int(count),
                "kind": kind,
            }
        )
        print(
            f"[Robustness {task}/{experiment}] {stage}: {count:,} ({kind})", flush=True
        )

    for task in ("mces", "ed"):
        df = meta[task].copy()
        df["truth"] = models[BASE][task]["true"]
        for name, res in models.items():
            df[name] = res[task]["pred"]
        report(task, "initial", len(df))
        df = df.loc[masks[task]].copy()
        report(task, "shared finite predictions", len(df))
        for field in (
            "identity",
            "adduct",
            "unit",
            "polarity",
            "activation",
            "ionization",
        ):
            for side in (0, 1):
                col = f"{field}_{side}"
                report(task, f"missing {col}", df[col].isin(MISSING).sum())
        for side in (0, 1):
            report(task, f"invalid ce_{side}", (~np.isfinite(df[f"ce_{side}"])).sum())
            df[f"unit_{side}"] = df[f"unit_{side}"].replace(
                list(MISSING), "Unspecified"
            )
        report(
            task,
            "both CE units unspecified",
            ((df.unit_0 == "Unspecified") & (df.unit_1 == "Unspecified")).sum(),
        )
        required = [
            f"{f}_{s}"
            for f in ("identity", "adduct", "polarity", "activation", "ionization")
            for s in (0, 1)
        ]
        df = df.loc[~df[required].isin(MISSING).any(axis=1)].copy()
        report(task, "complete required metadata", len(df))
        df = df.loc[np.isfinite(df.ce_0) & np.isfinite(df.ce_1)].copy()
        report(task, "finite CE values", len(df))
        df = df.loc[df.unit_0 == df.unit_1].copy()
        report(task, "compatible CE units (including both unspecified)", len(df))
        df["gap"] = (df.ce_0 - df.ce_1).abs()
        df["same_adduct"] = df.adduct_0 == df.adduct_1
        df["same_compound"] = df.identity_0 == df.identity_1
        # Match both endpoints on polarity, activation, ionization and CE units.
        controls = ["identity_0", "identity_1", "unit_0"] + [
            f"{f}_{s}" for f in ("polarity", "activation", "ionization") for s in (0, 1)
        ]
        for exp, _ in EXPERIMENTS:
            sub = df.loc[
                df.same_compound if exp.startswith("same_") else ~df.same_compound
            ].copy()
            report(task, "molecular identity selection", len(sub), exp)
            # Identical molecules: MCES distance 0; ED is a similarity class, so identity is the highest class.
            if exp.startswith("same_"):
                sub = sub.loc[
                    np.isclose(
                        sub.truth, 0.0 if task == "mces" else np.nanmax(df.truth)
                    )
                ]
            report(task, "ground truth selection", len(sub), exp)
            if exp.endswith("_ce"):
                if exp.startswith("same_"):
                    sub = sub.loc[sub.same_adduct].copy()
                sub = sub.loc[(sub.gap <= similar) | (sub.gap >= divergent)].copy()
                sub["condition"] = np.where(sub.gap <= similar, "Matched", "Mismatched")
                keys = controls + ["adduct_0", "adduct_1"]
            else:
                sub = sub.loc[sub.gap <= ce_match].copy()
                # Match CE levels across conditions: both pairs of a block share a mean-CE level
                # (width ce_block_width), so a 19 vs 21 eV pair can match a 20 vs 20 eV pair.
                sub["ce_level"] = np.floor((sub.ce_0 + sub.ce_1) / 2 / ce_block_width)
                sub["condition"] = np.where(sub.same_adduct, "Matched", "Mismatched")
                keys = controls + ["ce_level"]
            report(task, "after condition filters", len(sub), exp)
            for condition in ("Matched", "Mismatched"):
                report(task, condition, int((sub.condition == condition).sum()), exp)
            n_groups = n_both = n_valid = n_used = 0
            identities = set()
            for key, g in sub.groupby(keys, sort=False):
                n_groups += 1
                if g.condition.nunique() != 2:
                    continue
                n_both += 1
                if not np.allclose(g.truth, g.truth.iloc[0]):
                    continue
                n_valid += 1
                n_used += len(g)
                identities.add((key[0], key[1]))
                for condition, h in g.groupby("condition"):
                    for model in (BASE, META):
                        errors = h[model] - h.truth
                        records.append(
                            {
                                "task": task,
                                "experiment": exp,
                                "molecule_0": key[0],
                                "molecule_1": key[1],
                                "match_id": repr(key),
                                "condition": condition,
                                "model": model,
                                "truth": h.truth.iloc[0],
                                "prediction": h[model].mean(),
                                "error": errors.mean(),
                                "mae": errors.abs().mean(),
                                "mse": (errors**2).mean(),
                                "n_spectra_pairs": len(h),
                            }
                        )
            report(task, "candidate blocks", n_groups, exp, "blocks")
            report(task, "blocks with both conditions", n_both, exp, "blocks")
            report(task, "accepted blocks", n_valid, exp, "blocks")
            report(task, "accepted spectral pairs", n_used, exp)
            report(
                task,
                "accepted molecular relationships",
                len(identities),
                exp,
                "molecular_pairs",
            )
    if output is not None:
        Path(output).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(profile).to_csv(
            Path(output) / "robustness_profiling.csv", index=False
        )
    return pd.DataFrame(records)


def aggregate_robustness(obs):
    # Equal weight per molecular pair, then per matched acquisition block.
    keys = ["task", "experiment", "molecule_0", "molecule_1", "condition", "model"]
    return obs.groupby(keys, as_index=False).agg(
        error=("error", "mean"),
        mae=("mae", "mean"),
        mse=("mse", "mean"),
        prediction=("prediction", "mean"),
        truth=("truth", "mean"),
        n_blocks=("match_id", "nunique"),
    )


def rank_representative_pairs(sub):
    """Rank complete MCES pairs by distance to population median behavior.








    Six features: signed drift and signed errors in both conditions for
    each model. Scale by IQR; fall back to SD for zero IQR, and ignore
    constant features. No preference for positive metadata improvement.
    """
    keys = ["molecule_0", "molecule_1"]
    if sub.empty:
        return pd.DataFrame()
    records = []
    for model, tag in ((BASE, "baseline"), (META, "metadata")):
        part = sub[sub.model == model]
        w = part.pivot(index=keys, columns="condition", values="error")
        if not {"Matched", "Mismatched"}.issubset(w.columns):
            return pd.DataFrame()
        w = w[["Matched", "Mismatched"]].rename(
            columns={
                "Matched": tag + "_matched_error",
                "Mismatched": tag + "_mismatched_error",
            }
        )
        w[tag + "_drift"] = w[tag + "_mismatched_error"] - w[tag + "_matched_error"]
        records.append(w)
    features = (
        pd.concat(records, axis=1, join="inner")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    if features.empty:
        return pd.DataFrame()
    truth = sub.groupby(keys).truth.agg(["min", "max"])
    valid = np.isclose(truth["min"], truth["max"], rtol=0, atol=1e-8)
    features = features.join(truth.loc[valid, "min"].rename("truth"), how="inner")
    features = features[np.isfinite(features.truth)]
    if features.empty:
        return pd.DataFrame()
    x = features.drop(columns="truth")
    median = x.median()
    scale = x.quantile(0.75) - x.quantile(0.25)
    scale = scale.where(scale > 1e-12, x.std(ddof=0))
    active = scale > 1e-12
    features["selection_score"] = (
        ((x.loc[:, active] - median[active]).abs() / scale[active]).mean(axis=1)
        if active.any()
        else 0.0
    )
    for col in x.columns:
        features[col + "_population_median"] = median[col]
        features[col + "_scale"] = scale[col]
    features["n_candidates"] = len(features)
    return (
        features.reset_index()
        .sort_values(["selection_score"] + keys)
        .reset_index(drop=True)
    )


def plot_robustness(obs, output, simulated=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if obs.empty:
        print(
            "No eligible matched acquisition blocks; robustness plots skipped.",
            flush=True,
        )
        return
    agg = aggregate_robustness(obs)
    obs.to_csv(output / "robustness_matched_blocks.csv", index=False)
    agg.to_csv(output / "robustness_molecular_pairs.csv", index=False)
    summary = (
        agg.groupby(["task", "experiment", "condition", "model"])
        .agg(
            bias=("error", "mean"),
            mae=("mae", "mean"),
            error_sd=("error", "std"),
            n_molecular_pairs=("error", "size"),
        )
        .reset_index()
    )
    summary.to_csv(output / "robustness_summary.csv", index=False)
    drift = (
        agg.pivot(
            index=["task", "experiment", "molecule_0", "molecule_1", "model"],
            columns="condition",
            values="prediction",
        )
        .dropna()
        .reset_index()
    )
    drift["drift"] = drift.Mismatched - drift.Matched
    drift.to_csv(output / "robustness_drift.csv", index=False)
    fig, axes = plt.subplots(4, 2, figsize=(10, 13), layout="constrained")
    for i, (exp, title) in enumerate(EXPERIMENTS):
        for j, task in enumerate(("mces", "ed")):
            ax = axes[i, j]
            sub = agg[(agg.experiment == exp) & (agg.task == task)]
            for k, cond in enumerate(("Matched", "Mismatched")):
                for m, model in enumerate((BASE, META)):
                    v = sub.loc[
                        (sub.condition == cond) & (sub.model == model), "error"
                    ].to_numpy()
                    x = k + (m - 0.5) * 0.34
                    if len(v) > 1 and np.ptp(v) > 1e-12:
                        parts = ax.violinplot(
                            v, [x], widths=0.30, showextrema=False, showmedians=True
                        )
                        for b in parts["bodies"]:
                            b.set_facecolor(ROB_COLORS[model])
                            b.set_alpha(0.5)
                        parts["cmedians"].set_color(ROB_COLORS[model])
                    elif len(v):
                        ax.scatter([x], [v[0]], color=ROB_COLORS[model], s=20)
            n = sub[["molecule_0", "molecule_1"]].drop_duplicates().shape[0]
            ax.set_title(
                f"{chr(97 + i)}  {title} | {task.upper()} (n={n})", fontsize=10
            )
            ax.axhline(0, color="0.3", ls="--", lw=1)
            ax.set_ylabel("Signed prediction error")
            ax.set_xticks(
                [0, 1],
                ["Similar CE", "Divergent CE"]
                if exp.endswith("_ce")
                else ["Same adduct", "Different adduct"],
            )
            ax.set_xlim(-0.5, 1.5)
            if not n:
                ax.text(
                    0.5,
                    0.5,
                    "No eligible matched sets",
                    transform=ax.transAxes,
                    ha="center",
                )
            style_axis(ax)
    fig.legend(
        handles=[Patch(facecolor=c, label=m) for m, c in ROB_COLORS.items()],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        ("SIMULATED — " if simulated else "")
        + "Acquisition-induced structural-distance errors"
    )
    save_figure(fig, output / "acquisition_robustness_violins")
    # Select examples by joint centrality, never by improvement ranking.
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    selected = []
    audits = []
    for ax, (exp, title) in zip(axes.flat, EXPERIMENTS):
        sub = agg[(agg.experiment == exp) & (agg.task == "mces")]
        ranked = rank_representative_pairs(sub)
        if ranked.empty:
            ax.set_title(title)
            ax.text(0.5, 0.5, "No eligible sets", transform=ax.transAxes, ha="center")
            continue
        ranked["experiment"] = exp
        audits.append(ranked)
        chosen = ranked.iloc[0]
        selected.append(chosen.to_dict())
        s = sub[
            (sub.molecule_0 == chosen.molecule_0)
            & (sub.molecule_1 == chosen.molecule_1)
        ]
        for m, model in enumerate((BASE, META)):
            v = (
                s[s.model == model]
                .set_index("condition")
                .reindex(["Matched", "Mismatched"])
                .prediction
            )
            bars = ax.bar(
                np.arange(2) + (m - 0.5) * 0.34, v, 0.32, color=ROB_COLORS[model]
            )
            ax.bar_label(bars, fmt="%.2f", fontsize=8)
        ax.axhline(chosen.truth, color="0.2", ls="--", label="True MCES")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(
            [0, 1],
            ["Similar CE", "Divergent CE"]
            if exp.endswith("_ce")
            else ["Same adduct", "Different adduct"],
        )
        ax.set_ylabel("Predicted MCES")
        style_axis(ax)
    pd.DataFrame(selected).to_csv(
        output / "robustness_selected_examples.csv", index=False
    )
    if audits:
        pd.concat(audits, ignore_index=True).to_csv(
            output / "robustness_example_selection_audit.csv", index=False
        )
    fig.legend(
        handles=[Patch(facecolor=c, label=m) for m, c in ROB_COLORS.items()]
        + [Line2D([], [], color="0.2", ls="--", label="True MCES")],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        ("SIMULATED — " if simulated else "")
        + "Fixed molecular relationships under changing acquisition conditions"
    )
    save_figure(fig, output / "acquisition_robustness_example")


def plot_cross_adduct_matrix(models, meta, masks, output, bins=40):
    """Pool unordered adduct combinations; plot shared-bin probability histograms."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+"]
    labels = ["[M+H]+", "[M−H]−", "[M+Na]+"]

    def normalize(s):
        return (
            s.astype(str)
            .str.replace("−", "-", regex=False)
            .str.replace(" ", "", regex=False)
        )

    a = normalize(meta["mces"]["adduct_0"]).to_numpy()
    b = normalize(meta["mces"]["adduct_1"]).to_numpy()
    valid = np.asarray(masks["mces"], dtype=bool)
    errors = {
        name: np.abs(res["mces"]["pred"] - res["mces"]["true"])
        for name, res in models.items()
    }
    valid = valid & np.isin(a, adducts) & np.isin(b, adducts)
    for e in errors.values():
        valid &= np.isfinite(e)
    maximum = max(
        (float(e[valid].max()) for e in errors.values() if valid.any()), default=1.0
    )
    edges = np.linspace(0, max(maximum, 1.0), int(bins) + 1)
    fig, axes = plt.subplots(
        3, 3, figsize=(11, 9), sharex=True, sharey=True, layout="constrained"
    )
    colors = {BASE: "#e49b47", META: "#3478aa"}
    rows = []
    for i, x in enumerate(adducts):
        for j, y in enumerate(adducts):
            ax = axes[i, j]
            mask = valid & (((a == x) & (b == y)) | ((a == y) & (b == x)))
            n = int(mask.sum())
            maes = {}
            for name in (BASE, META):
                values = errors[name][mask]
                maes[name] = float(values.mean()) if n else np.nan
                if n:
                    ax.hist(
                        values,
                        bins=edges,
                        weights=np.full(n, 1.0 / n),
                        color=colors[name],
                        alpha=0.45,
                        edgecolor=colors[name],
                        linewidth=0.5,
                    )
                    ax.axvline(
                        maes[name], color=colors[name], linestyle="--", linewidth=1.5
                    )
            if n:
                ax.text(
                    0.97,
                    0.96,
                    f"n = {n:,}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=9,
                )
                for k, name in enumerate((BASE, META)):
                    ax.text(
                        0.97,
                        0.84 - k * 0.10,
                        f"MAE = {maes[name]:.2f}",
                        color=colors[name],
                        transform=ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=9,
                    )
            else:
                ax.text(
                    0.5, 0.5, "No eligible pairs", transform=ax.transAxes, ha="center"
                )
            if i == 0:
                ax.set_title(labels[j], fontweight="bold")
            if j == 0:
                ax.set_ylabel(labels[i], fontweight="bold")
            ax.set_xlim(edges[0], edges[-1])
            ax.grid(axis="y", alpha=0.15)
            ax.set_axisbelow(True)
            rows.append(
                {
                    "adduct_0": x,
                    "adduct_1": y,
                    "n_pairs": n,
                    "baseline_mae": maes[BASE],
                    "metadata_mae": maes[META],
                    "mae_improvement": maes[BASE] - maes[META],
                    "mirrored_cell": i > j,
                }
            )
    fig.supxlabel("Absolute MCES prediction error")
    fig.supylabel("Fraction of spectrum pairs per bin")
    fig.suptitle(
        "Cross-adduct structural-distance prediction performance", fontweight="bold"
    )
    fig.legend(
        handles=[
            Patch(facecolor=colors[BASE], alpha=0.6, label="Baseline SIMBA"),
            Patch(facecolor=colors[META], alpha=0.6, label="Metadata SIMBA"),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    pd.DataFrame(rows).to_csv(output / "cross_adduct_mces_mae.csv", index=False)
    save_figure(fig, output / "cross_adduct_mces_error_matrix")


def run_stratified_inference(cfg: DictConfig):
    output = Path(OmegaConf.select(cfg, "analysis.output_dir", default=str(PAPER_DIR)))
    output.mkdir(parents=True, exist_ok=True)
    min_pairs = int(OmegaConf.select(cfg, "analysis.min_pairs", default=10))
    metadata_dir = Path(cfg.paths.checkpoint_dir)
    baseline_dir = Path(
        OmegaConf.select(cfg, "analysis.baseline_checkpoint_dir", default=None)
        or metadata_dir.parent / BASELINE_MODEL_NAME
    )
    if cfg.data.use_tanimoto:
        raise ValueError(
            "This figure requires MCES distance targets, not Tanimoto targets"
        )
    ed, mc, _ = load_inference_data(cfg)
    raw_pairs = {"ed": ed, "mces": mc}
    ed, mc = select_pairs(cfg, ed, mc)
    pairs = {"ed": ed, "mces": mc}
    meta = {t: metadata_for_pairs(p) for t, p in pairs.items()}
    original = {f: cfg.model.features[f] for f in ALL_FLAGS}
    try:
        set_flags(cfg, set())
        baseline_model = load_model_for_inference(
            cfg, str(checkpoint_file(cfg, baseline_dir))
        )
        baseline = infer_variant(cfg, baseline_model, pairs, BASE)
        del baseline_model
        set_flags(cfg, ALL_FLAGS)
        metadata_model = load_model_for_inference(
            cfg, str(checkpoint_file(cfg, metadata_dir))
        )
        full = infer_variant(cfg, metadata_model, pairs, META)
        models = {BASE: baseline, META: full}
        masks = shared_masks(models.values(), full)
        overall = tidy_summary(models, masks)
        strata = compare_strata(models, meta, masks, min_pairs)
        common = common_regime(models, meta, masks)
        plot_cross_adduct_matrix(
            models,
            meta,
            masks,
            output,
            bins=int(OmegaConf.select(cfg, "analysis.cross_adduct_bins", default=40)),
        )
        overall.to_csv(output / "overall_model_comparison_mae.csv", index=False)
        strata.to_csv(output / "stratified_model_comparison_mae.csv", index=False)
        strata[strata.model == META].to_csv(
            output / "acquisition_regime_mae.csv", index=False
        )
        common.to_csv(output / "common_regime_preservation.csv", index=False)
        if OmegaConf.select(cfg, "analysis.run_robustness", default=True):
            expand = bool(
                OmegaConf.select(cfg, "analysis.expand_matched_sets", default=True)
            )
            rpairs = (
                {t: build_matched_pairs(p, cfg, t) for t, p in raw_pairs.items()}
                if expand
                else raw_pairs
            )
            rmeta = {t: robustness_metadata(p, cfg) for t, p in rpairs.items()}
            if expand or cfg.inference.uniformize_testing:
                set_flags(cfg, set())
                rbmodel = load_model_for_inference(
                    cfg, str(checkpoint_file(cfg, baseline_dir))
                )
                rb = infer_variant(cfg, rbmodel, rpairs, "Robustness baseline")
                del rbmodel
                set_flags(cfg, ALL_FLAGS)
                rf = infer_variant(cfg, metadata_model, rpairs, "Robustness metadata")
            else:
                rb, rf = baseline, full
            rm = {BASE: rb, META: rf}
            rmask = shared_masks(rm.values(), rf)
            obs = matched_observations(
                rmeta,
                rm,
                rmask,
                float(OmegaConf.select(cfg, "analysis.ce_similar", default=5)),
                float(OmegaConf.select(cfg, "analysis.ce_divergent", default=20)),
                float(OmegaConf.select(cfg, "analysis.ce_match", default=5)),
                output=output,
                ce_block_width=float(
                    OmegaConf.select(cfg, "analysis.ce_block_width", default=10)
                ),
            )
            plot_robustness(obs, output)
        if OmegaConf.select(cfg, "analysis.run_sensitivity", default=True):
            variants = (
                [("No metadata", set())]
                + [(f"{label} only", {flag}) for flag, label in FEATURE_FLAGS]
                + [("All metadata", ALL_FLAGS)]
            )
            # Reuse the full result; all sensitivity variants share finite support.
            results = []
            for label, active in variants:
                set_flags(cfg, active)
                res = (
                    full
                    if active == ALL_FLAGS
                    else infer_variant(cfg, metadata_model, pairs, label)
                )
                results.append((label, active, res))
            smasks = shared_masks([r for _, _, r in results], full)
            sensitivity = pd.DataFrame(
                [sensitivity_row(lab, r, smasks, a) for lab, a, r in results]
            )
            sensitivity.to_csv(
                output / "metadata_flag_sensitivity_mae.csv", index=False
            )
            plot_composite(overall, strata, common, sensitivity, output)
        if OmegaConf.select(cfg, "analysis.run_leave_one_out", default=True):
            # Preserve the existing leave-one-out analysis.
            removals = [
                ("All metadata", set()),
                ("Without polarity + adduct", {"use_ion_mode", "use_adduct"}),
                ("Without adduct", {"use_adduct"}),
                ("Without CE", {"use_ce"}),
                ("Without activation", {"use_ion_activation"}),
                ("Without ionization", {"use_ion_method"}),
            ]
            loo = []
            for label, removed in removals:
                active = ALL_FLAGS - removed
                set_flags(cfg, active)
                res = (
                    full
                    if not removed
                    else infer_variant(cfg, metadata_model, pairs, label)
                )
                loo.append((label, active, res))
            lmasks = shared_masks([r for _, _, r in loo], full)
            leave = pd.DataFrame(
                [sensitivity_row(lab, r, lmasks, a) for lab, a, r in loo]
            )
            for t in ("mces", "ed"):
                leave[f"{t}_delta_mae"] = leave[f"{t}_mae"] - leave[f"{t}_mae"].iloc[0]
            leave.to_csv(output / "metadata_leave_one_out_mae.csv", index=False)
            fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
            plot_sensitivity(
                ax, leave, letter="", title="Leave-one-out metadata sensitivity"
            )
            save_figure(fig, output / "metadata_leave_one_out_mae")
        print(f"Saved results to {output}", flush=True)
        m = summarize(full, masks)
        return {
            "ed_correlation": m["ed"]["spearman"],
            "mces_correlation": m["mces"]["spearman"],
            "ed_mae": m["ed"]["mae"],
            "ed_accuracy": m["ed"]["accuracy"],
            "mces_mae": m["mces"]["mae"],
            "output_dir": str(output),
        }
    finally:
        _DATASETS.clear()
        for f, v in original.items():
            cfg.model.features[f] = v


def run_metadata_sensitivity_analysis(cfg):
    return run_stratified_inference(cfg)


def run_inference(cfg):
    return run_stratified_inference(cfg)


@hydra.main(
    version_base=None,
    config_path="/home/spiedrahita/simba/simba/configs",
    config_name="config",
)
def main(cfg):
    return run_stratified_inference(cfg)


if __name__ == "__main__":
    main()
