#!/usr/bin/env python3
"""Analog discovery using modified cosine, SIMBA baseline and SIMBA metadata.






Generated from run_analog_discovery_all_algorithms_incremental.ipynb.
"""

import copy
import os
import pickle

import matplotlib


matplotlib.use("Agg") if "--show" not in __import__("sys").argv else None
import matplotlib.pyplot as plt
import numpy as np
from hydra import compose, initialize_config_dir
from rdkit import Chem
from tqdm.auto import tqdm

from simba.analog_discovery.simba_analog_discovery import AnalogDiscovery
from simba.core.data.preprocessor import Preprocessor
from simba.core.models.simba_model import Simba
from simba.utils.config_utils import get_config_path
from simba.workflows.utils import load_spectra


try:
    from matchms import Spectrum as MatchmsSpectrum
    from matchms.similarity import ModifiedCosine
except ImportError:
    MatchmsSpectrum = None
    ModifiedCosine = None


# ## Analog discovery using SIMBA and modified cosine sequentially


# This notebook runs the analog-discovery workflow sequentially with two retrieval backends:
#
# 1. **SIMBA**, using MCES/edit-distance predictions and SIMBA ranking.
# 2. **Modified cosine**, using `matchms.similarity.ModifiedCosine`.
#
# The notebook stores the outputs for all methods in a single pickle file: `analog_discovery_simba_modified_cosine_results.pkl`.
#
# **Important:** results are now written incrementally after each algorithm finishes. For example, once SIMBA completes, the pickle is immediately updated before modified cosine starts. This avoids losing completed results if a later algorithm fails. The write is done atomically through a temporary `.tmp` file followed by `os.replace`.
#
# For the original downstream inspection/plotting cells, set `PLOT_SCORING_METHOD` to choose which method is loaded as the active `ranking`.
#
# The script also computes and plots normalized MCES distances for both algorithms using violin + boxplot overlays.


# ## Libraries


# ## Defining parameters


# Define the default configuration variables


# %% Cell 10
written_spectra_file = "/home/spiedrahita/simba/all_spectrums_reference.pkl"
OPEN_REFERENCE_SPECTRA = False
WRITE_REFERENCE_SPECTRA = False


# Run both retrieval backends sequentially.
RUN_MODIFIED_COSINE = False
RUN_LIBRARY_DENSIFICATION = False
NORMALIZED_MCES_THRESHOLD = 0.30
SCORING_METHODS = ["simba_baseline", "simba_metadata"]
VALID_SCORING_METHODS = set(SCORING_METHODS)
invalid_methods = set(SCORING_METHODS) - VALID_SCORING_METHODS
if invalid_methods:
    raise ValueError(
        f"Invalid scoring methods: {invalid_methods}. Valid methods: {VALID_SCORING_METHODS}"
    )


# Method used by the downstream visualization/inspection cells after all algorithms finish.
# The pickle file always contains all methods, regardless of this value.
PLOT_SCORING_METHOD = "simba_metadata"
if PLOT_SCORING_METHOD not in SCORING_METHODS:
    raise ValueError(
        f"PLOT_SCORING_METHOD must be one of {SCORING_METHODS}, got {PLOT_SCORING_METHOD!r}"
    )


## MAIN PARAMETERS
SUFIX = "_20261120"
REMOVE_REDUNDANT_SPECTRA = False
GOOD_QUALITY_FILTERING = False
USE_NEW_RANKING = False
USE_TFS_SPECTRA = True
RETURN_UNIQUE_COMPOUNDS = True
USE_POSITIVE_DATA = True
USE_NEGATIVE_DATA = True
TARGET_ADDUCT = None


# REST OF PARAMETERS
USE_METADATA = True
USE_SIMBA_ORIGINAL = False  # Both checkpoints are now explicitly configured
PUT_METADATA_TO_ZEROS_REFERENCE = False
PUT_METADATA_TO_ZEROS_QUERY = False
# Modified cosine parameters.
FRAGMENT_TOLERANCE = 0.1
PRECURSOR_TOLERANCE = 1.0  # kept explicit for reproducibility; matchms ModifiedCosine uses fragment tolerance here
MIN_MATCHED_PEAKS = 1


import argparse


parser = argparse.ArgumentParser()
parser.add_argument(
    "--baseline-checkpoint",
    default="/data/simba_files_/training_files_new_encoding/ms2_merged_ref_auto_stratified_baseline/best_model.ckpt",
)
parser.add_argument(
    "--metadata-checkpoint",
    default="/data/simba_files_/training_files_new_encoding/ms2_merged_ref_auto_stratified/best_model.ckpt",
)
parser.add_argument("--fast", action="store_true")
parser.add_argument("--n-query", type=int, default=10)
parser.add_argument("--n-reference", type=int, default=1000)
parser.add_argument("--paired-only", action="store_true")
parser.add_argument("--show", action="store_true")
parser.add_argument(
    "--modified-cosine", action="store_true", default=RUN_MODIFIED_COSINE
)
parser.add_argument(
    "--library-densification", action="store_true", default=RUN_LIBRARY_DENSIFICATION
)
args = parser.parse_args()
if args.modified_cosine:
    SCORING_METHODS.insert(0, "modified_cosine")
VALID_SCORING_METHODS = set(SCORING_METHODS)
for checkpoint in (args.baseline_checkpoint, args.metadata_checkpoint):
    if not os.path.isfile(checkpoint):
        parser.error(f"Checkpoint not found: {checkpoint}")
if os.path.realpath(args.baseline_checkpoint) == os.path.realpath(
    args.metadata_checkpoint
):
    parser.error("Baseline and metadata checkpoints must be different")
FAST_MODE = args.fast
if min(args.n_query, args.n_reference) < 1:
    parser.error("Sample sizes must be positive")
if FAST_MODE:
    SUFIX += f"_fast_q{args.n_query}_r{args.n_reference}"
SUFIX += "_adduct_analysis_four_panels"
SUFIX += "_with_cosine" if args.modified_cosine else "_simba_only"
if args.library_densification:
    SUFIX += "_densification"
TOP_K = 10
RANDOM_SEED = 42
OUTPUT_DIR = "/data/simba_files_/"
if USE_TFS_SPECTRA:
    OUTPUT_PICKLE_FILE = os.path.join(
        OUTPUT_DIR, f"analog_discovery_simba_modified_cosine_results_tf_{SUFIX}.pkl"
    )
else:
    OUTPUT_PICKLE_FILE = os.path.join(
        OUTPUT_DIR, f"analog_discovery_simba_modified_cosine_results_msnlib_{SUFIX}.pkl"
    )
# Incremental persistence options.
# If True, already-finished methods found in OUTPUT_PICKLE_FILE are reused instead of recomputed.
RESUME_FROM_EXISTING_PICKLE = False


print(f"Will run scoring methods sequentially: {SCORING_METHODS}")
print(f"Combined results pickle: {OUTPUT_PICKLE_FILE}")
print(f"Downstream plots will use: {PLOT_SCORING_METHOD}")


# %% Cell 11
# The original SIMBA checkpoint does not use the extended metadata features.
if USE_SIMBA_ORIGINAL or not USE_METADATA:
    raise ValueError(
        "This comparison requires USE_METADATA=True and USE_SIMBA_ORIGINAL=False"
    )


# %% Cell 12
# Initialize Hydra config
config_path = get_config_path()
with initialize_config_dir(config_dir=str(config_path), version_base=None):
    cfg = compose(config_name="config")


# %% Cell 13
if USE_METADATA:
    cfg.model.features.use_ce = True
    cfg.model.features.use_ion_mode = True
    cfg.model.features.use_adduct = True
    cfg.model.features.use_ion_method = True
    cfg.model.features.use_ion_activation = True
    cfg.model.use_ce = True
    cfg.model.use_adduct = True
    cfg.model.use_ion_method = True
    cfg.model.use_ion_activation = True
else:
    cfg.model.features.use_ce = False
    cfg.model.features.use_ion_mode = False
    cfg.model.features.use_adduct = False
    cfg.model.features.use_ion_method = False
    cfg.model.features.use_ion_activation = False
    cfg.model.features.use_only_protonized_adducts = False
    cfg.model.use_ce = False
    cfg.model.use_adduct = False
    cfg.model.use_ion_method = False
    cfg.model.use_ion_activation = False
cfg.model.features.use_only_protonized_adducts = False
cfg.preprocessing = "tfs_auto"
cfg.hardware.accelerator = "cpu"
cfg.data.preprocessing.min_n_peaks = 6


#


# %% Cell 16
cfg.model.features.use_ce


# Location of model saved, reference spectra in mgf file (MASSSPECGYM), an query spectra (CASMI)


# %% Cell 19
model_location = args.metadata_checkpoint
baseline_model_location = args.baseline_checkpoint
baseline_cfg = copy.deepcopy(cfg)
for feature in (
    "use_ce",
    "use_ion_mode",
    "use_adduct",
    "use_ion_method",
    "use_ion_activation",
):
    setattr(baseline_cfg.model.features, feature, False)
    if feature in baseline_cfg.model:
        setattr(baseline_cfg.model, feature, False)
    setattr(cfg.model.features, feature, True)
    if feature in cfg.model:
        setattr(cfg.model, feature, True)
baseline_cfg.model.features.use_only_protonized_adducts = False


# reference_file = "/data/tutorial_files/MassSpecGym.mgf"
# reference_file = "/data/tutorial_files/ALL_GNPS_NO_PROPOGATED_wb.mgf
if USE_TFS_SPECTRA:
    reference_file = "/data/simba_files/tfs_ms2_ref.mgf"
    # reference_file = "/data/simba_files_/tfs_ms2_merged_ref_auto.mgf"
else:
    reference_file = "/data/simba_files/msnlib_filtered.mgf"
# reference_file = "/data/simba_files/nist_spectra_protonized.mgf"


casmi_file = "/data/tutorial_files/casmi_all_spectra.mgf"


# %% Cell 20
model_location


# ## Load spectra


# Let's load the reference spectra and query spectra. This code already carries out a preprocessing of the files obtaining only protonized adducts and spectra with at least more than 6 peaks.


# %% Cell 23
cfg.model.features.use_only_protonized_adducts


# %% Cell 25
if OPEN_REFERENCE_SPECTRA:
    with open(written_spectra_file, "rb") as f:
        data = pickle.load(f)
    all_spectrums_reference = data["all_spectrums_reference"]
else:
    all_spectrums_reference = load_spectra(
        reference_file,
        cfg,
        use_gnps_format=False,
        use_only_protonized_adducts=cfg.model.features.use_only_protonized_adducts,
        n_samples=10000000,
    )


# %% Cell 26
print(f"Number of spectra in reference: {len(all_spectrums_reference)}")


# %% Cell 27
print(f"Number of spectra loaded from reference: {len(all_spectrums_reference)}")


# %% Cell 28
all_spectrums_query = load_spectra(
    casmi_file,
    cfg,
    use_gnps_format=False,
    use_only_protonized_adducts=cfg.model.features.use_only_protonized_adducts,
)


# %% Cell 29
print(f"Number of spectra loaded from query: {len(all_spectrums_query)}")


# %% Cell 30
pp = Preprocessor()


# %% Cell 31
## filtering REFERENCE
import copy


all_spectrums_reference_processed = [copy.deepcopy(s) for s in all_spectrums_reference]
all_spectrums_reference_processed = [
    pp.preprocess_spectrum(
        s,
        fragment_tol_mass=10,
        fragment_tol_mode="ppm",
        min_intensity=0.01,
        max_num_peaks=1000,
        scale_intensity="root",
    )
    for s in all_spectrums_reference_processed
]


all_spectrums_reference = [
    s_original
    for s_original, s_processed in zip(
        all_spectrums_reference, all_spectrums_reference_processed
    )
    if len(s_processed.mz) >= cfg.data.preprocessing.min_n_peaks
]


print(f"Basic filtering: {len(all_spectrums_reference)}")
### Filtering for good quality:


if GOOD_QUALITY_FILTERING:
    all_spectrums_reference_processed = [
        copy.deepcopy(s) for s in all_spectrums_reference
    ]
    all_spectrums_reference_processed = [
        pp.preprocess_spectrum(
            s,
            fragment_tol_mass=10,
            fragment_tol_mode="ppm",
            min_intensity=0.1,
            max_num_peaks=1000,
            scale_intensity="root",
        )
        for s in all_spectrums_reference_processed
    ]

    all_spectrums_reference = [
        s_original
        for s_original, s_processed in zip(
            all_spectrums_reference, all_spectrums_reference_processed
        )
        if len(s_processed.mz) >= 3
    ]

    print(f"Extra filtering: {len(all_spectrums_reference)}")


# only ms2
all_spectrums_reference_new = []
for i, s in enumerate(all_spectrums_reference):
    if "mslevel" not in s.params:
        all_spectrums_reference[i].params["mslevel"] = 2
        all_spectrums_reference_new.append(all_spectrums_reference[i])
    else:
        if s.params["mslevel"] == "2":
            all_spectrums_reference_new.append(all_spectrums_reference[i])
all_spectrums_reference = all_spectrums_reference_new


# %% Cell 32
len(all_spectrums_reference)


# %% Cell 33
import pickle


if WRITE_REFERENCE_SPECTRA:
    data = {}
    with open(written_spectra_file, "wb") as f:
        data["all_spectrums_reference"] = all_spectrums_reference
        pickle.dump(data, f)


# %% Cell 34
len(all_spectrums_reference)


# %% Cell 35


# %% Cell 37
def original_adduct(s):
    value = s.params.get("adduct")
    if value is None:
        return None
    value = "".join(str(value).split())
    return (
        None
        if value.lower() in {"", "none", "nan", "unknown", "n/a"}
        else value.replace("−", "-")
    )


original_adducts = {
    id(s): original_adduct(s) for s in all_spectrums_query + all_spectrums_reference
}
original_ion_modes = {
    id(s): str(s.params.get("ionmode", "")).lower()
    for s in all_spectrums_query + all_spectrums_reference
}


## Refinement of
metadata_fields = [
    "ce",
    "ion_activation",
    "ionization_method",
    "adduct",
    "ionmode",
]


if USE_METADATA:
    if PUT_METADATA_TO_ZEROS_REFERENCE:
        for j, s in enumerate(all_spectrums_reference):
            all_spectrums_reference[j].params["ionization_method"] = "ESI"
            all_spectrums_reference[j].ionization_method = "ESI"
            all_spectrums_reference[j].params["ce"] = "30"
            all_spectrums_reference[j].ce = "30"
            all_spectrums_reference[j].params["ion_activation"] = "HCD"
            all_spectrums_reference[j].ion_activation = "HCD"
            all_spectrums_reference[j].params["adduct"] = "[M+H]+"
            all_spectrums_reference[j].adduct = "[M+H]+"
            all_spectrums_reference[j].params["ionmode"] = "positive"
            all_spectrums_reference[j].ionmode = "positive"
    else:
        # if not(USE_TFS_SPECTRA):
        for j, s in enumerate(all_spectrums_reference):
            if "[" in (s.params["ce"]):
                ce = s.params["ce"]
                ce = str(int(float(ce.strip("[]"))))
            else:
                ce = s.params["ce"]

            try:
                ce = str(int(float(ce)))
            except:
                ce = ce

            # print('')
            # print(f'Spec: {j}')
            # print(f'Collision energy value: {ce}')
            all_spectrums_reference[j].params["ce"] = ce
            all_spectrums_reference[j].ce = ce

            # print(f'Ionization method: {s.params["ionization_method"]}')
            all_spectrums_reference[j].params["ionization_method"] = s.params[
                "ionization_method"
            ]
            all_spectrums_reference[j].ionization_method = s.params["ionization_method"]

            # print(f'ion_activation: {s.params["ion_activation"]}')
            all_spectrums_reference[j].params["ion_activation"] = s.params[
                "ion_activation"
            ]
            all_spectrums_reference[j].ion_activation = s.params["ion_activation"]

            # print(f'adduct: {s.params["adduct"]}')
            all_spectrums_reference[j].params["adduct"] = s.params["adduct"]
            all_spectrums_reference[j].adduct = s.params["adduct"]

            # print(f'ionmode: {s.params["ionmode"].lower()}')
            all_spectrums_reference[j].params["ionmode"] = s.params["ionmode"].lower()
            all_spectrums_reference[j].ionmode = s.params["ionmode"]

else:
    for j, s in enumerate(all_spectrums_reference):
        new_params = {}
        for k in s.params:
            if k not in metadata_fields:
                new_params[k] = s.params[k]
        all_spectrums_reference[j].params = new_params


# %% Cell 38
if USE_METADATA:
    if PUT_METADATA_TO_ZEROS_QUERY:
        for j, s in enumerate(all_spectrums_query):
            all_spectrums_query[j].params["ionization_method"] = "ESI"
            all_spectrums_query[j].ionization_method = "ESI"
            all_spectrums_query[j].params["ce"] = "30"
            all_spectrums_query[j].ce = "30"
            all_spectrums_query[j].params["ion_activation"] = "HCD"
            all_spectrums_query[j].ion_activation = "HCD"
            all_spectrums_query[j].params["adduct"] = "[M+H]+"
            all_spectrums_query[j].adduct = "[M+H]+"
            all_spectrums_query[j].params["ionmode"] = "positive"
            all_spectrums_query[j].ionmode = "positive"


# %% Cell 40


# ## Remove smiles present in reference
print(f"Number of ref spectra: {len(all_spectrums_reference)}")


# %% Cell 42


# %% Cell 43
def canonicalize_smiles(smiles):
    if smiles is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


# Canonicalize query smiles
reference_smiles = [
    canonicalize_smiles(s.params["smiles"]) for s in all_spectrums_reference
]


reference_smiles_set = set(reference_smiles)
# Exclude queries present in the full reference library
all_spectrums_query = [
    spectrum
    for spectrum in all_spectrums_query
    if canonicalize_smiles(spectrum.params["smiles"]) not in reference_smiles_set
]


if REMOVE_REDUNDANT_SPECTRA:
    print("Redundant spectra: Lets remove redundant spectra")
    added_spectra = []
    all_spectrums_no_redundant = []
    for s, canon_s in zip(all_spectrums_reference, reference_smiles):
        if canon_s not in added_spectra:
            added_spectra.append(canon_s)
            all_spectrums_no_redundant.append(s)

    all_spectrums_reference = all_spectrums_no_redundant
    print(
        f"After removing redundant spectra we get {len(all_spectrums_reference)} spectra"
    )


# %% Cell 44
print(f"number of queries: {len(all_spectrums_query)}")


# ##  Let's check some spectra visually


# %% Cell 46


# ## Initialize model


### FITLER BY ION TYPE
if not (USE_POSITIVE_DATA):
    all_spectrums_reference = [
        s for s in all_spectrums_reference if original_ion_modes[id(s)] != "positive"
    ]
    all_spectrums_query = [
        s for s in all_spectrums_query if original_ion_modes[id(s)] != "positive"
    ]
if not (USE_NEGATIVE_DATA):
    all_spectrums_reference = [
        s for s in all_spectrums_reference if original_ion_modes[id(s)] != "negative"
    ]
    all_spectrums_query = [
        s for s in all_spectrums_query if original_ion_modes[id(s)] != "negative"
    ]


# FILTER BY ADDUCT:
if TARGET_ADDUCT is not None:
    all_spectrums_reference = [
        s
        for s in all_spectrums_reference
        if TARGET_ADDUCT in (original_adducts[id(s)] or "")
    ]
    all_spectrums_query = [
        s
        for s in all_spectrums_query
        if TARGET_ADDUCT in (original_adducts[id(s)] or "")
    ]
# Sample after eligibility and full-library identity exclusion.
if FAST_MODE:
    rng = np.random.default_rng(RANDOM_SEED)

    def sample_spectra(spectra, n):
        indices = rng.choice(len(spectra), min(n, len(spectra)), replace=False)
        return [spectra[i] for i in sorted(indices)]

    all_spectrums_query = sample_spectra(all_spectrums_query, args.n_query)
    all_spectrums_reference = sample_spectra(all_spectrums_reference, args.n_reference)
if not all_spectrums_query or not all_spectrums_reference:
    raise ValueError("No eligible query or reference spectra")
print(
    f"Scoring {len(all_spectrums_query)} queries x {len(all_spectrums_reference)} references"
)


# Here we load a simba model based on path specified in 'model_location'. The device to be used is set to 'cpu' unless you have access to a configures GPU. The argument cache_embeddings, allows to reuse embeddings already computed to accelerate future library searchs.


## Normalize reference
# for i,s in enumerate(all_spectrums_reference):
#    all_spectrums_reference[i].intensity = 100*np.array(s.intensity)/max(s.intensity)


# %% Cell 50
cfg.model.use_ce


# %% Cell 51
# Models are initialized sequentially in the scoring loop, with independent caches.
simba_model = None


# Based on the simba model created let's predict the substructure edit distance (sim_ed) and MCES distance (sim_mces)


# %% Cell 56
def _get_first_existing(obj, names, default=None):
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _get_param_first(spectrum, names, default=None):
    params = getattr(spectrum, "params", {}) or {}
    metadata = getattr(spectrum, "metadata", {}) or {}
    for name in names:
        if name in params and params[name] is not None:
            return params[name]
        if name in metadata and metadata[name] is not None:
            return metadata[name]
    return default


def _extract_peaks(spectrum):
    mz = _get_first_existing(spectrum, ["mz", "m/z", "mzs"])
    intensities = _get_first_existing(spectrum, ["intensity", "intensities"])

    if mz is None and hasattr(spectrum, "peaks"):
        mz = _get_first_existing(spectrum.peaks, ["mz", "mzs"])
    if intensities is None and hasattr(spectrum, "peaks"):
        intensities = _get_first_existing(spectrum.peaks, ["intensities", "intensity"])

    mz = np.asarray(mz, dtype=float)
    intensities = np.asarray(intensities, dtype=float)

    keep = np.isfinite(mz) & np.isfinite(intensities) & (intensities > 0)
    mz = mz[keep]
    intensities = intensities[keep]

    order = np.argsort(mz)
    return mz[order], intensities[order]


def _extract_precursor_mz(spectrum):
    precursor = _get_first_existing(spectrum, ["precursor_mz", "precursor"])
    if precursor is None:
        precursor = _get_param_first(
            spectrum,
            ["precursor_mz", "precursor", "pepmass", "parent_mass", "precursor_mass"],
        )

    if isinstance(precursor, (list, tuple, np.ndarray)):
        precursor = precursor[0] if len(precursor) > 0 else None

    try:
        return float(precursor)
    except Exception:
        return None


def to_matchms_spectrum(spectrum):
    if MatchmsSpectrum is None:
        raise ImportError(
            "matchms is required for modified_cosine. Install with: pip install matchms"
        )

    mz, intensities = _extract_peaks(spectrum)
    metadata = dict(getattr(spectrum, "params", {}) or {})
    metadata.update(dict(getattr(spectrum, "metadata", {}) or {}))
    precursor_mz = _extract_precursor_mz(spectrum)

    if precursor_mz is not None:
        metadata["precursor_mz"] = precursor_mz

    return MatchmsSpectrum(mz=mz, intensities=intensities, metadata=metadata)


def score_modified_cosine(query_spectrum, reference_spectrum, modified_cosine):
    score = modified_cosine.pair(query_spectrum, reference_spectrum)

    # matchms versions may return either a tuple-like score or a structured object.
    if isinstance(score, tuple):
        cosine, n_matches = score
    elif hasattr(score, "item") and getattr(score, "dtype", None) is not None:
        item = score.item()
        cosine = item[0]
        n_matches = item[1]
    else:
        try:
            cosine = score["score"]
            n_matches = score["matches"]
        except Exception:
            cosine = float(score)
            n_matches = np.nan

    if np.isnan(cosine) or (not np.isnan(n_matches) and n_matches < MIN_MATCHED_PEAKS):
        return 0.0, int(0 if np.isnan(n_matches) else n_matches)

    return float(cosine), int(0 if np.isnan(n_matches) else n_matches)


def get_top_k_candidates_unique(
    ranking,
    reference_spectra,
    k=10,
    unique_compounds=True,
):
    """
    Retrieve top-k candidates.
































































    If unique_compounds=True:
        1. Group all reference spectra by compound (canonical SMILES).
        2. For each query-compound pair, compute the MEDIAN of the original
           spectrum-level ranking scores.
        3. Rank compounds according to this median score (higher is better).
        4. Select the top-k compounds.
        5. For each selected compound, return the spectrum having the
           MAXIMUM original ranking score within that compound.
































































    Parameters
    ----------
    ranking : np.ndarray
        Shape (n_queries, n_reference_spectra).
        Original spectrum-level ranking, e.g.
        AnalogDiscovery.compute_ranking(...).
































































    reference_spectra : list
        Reference spectra corresponding to ranking columns.
































































    k : int
        Number of compounds/spectra to return.
































































    unique_compounds : bool
        If False, behaves as a standard spectrum-level top-k retrieval.
































































    Returns
    -------
    top_spectra : list[list]
        Representative spectrum for each selected compound.
































































    top_scores : np.ndarray
        Median compound ranking scores.
        Shape: (n_queries, k).
































































    top_indices : np.ndarray
        Reference-spectrum index of the highest-ranked spectrum
        belonging to each selected compound.
        Shape: (n_queries, k).
    """

    ranking = np.asarray(ranking)

    n_queries, n_references = ranking.shape

    if n_references != len(reference_spectra):
        raise ValueError(
            f"Ranking has {n_references} reference columns, "
            f"but reference_spectra has {len(reference_spectra)} spectra."
        )

    # ------------------------------------------------------------
    # Standard spectrum-level retrieval
    # ------------------------------------------------------------
    if not unique_compounds:
        k_eff = min(k, n_references)

        top_indices = np.argsort(
            ranking,
            axis=1,
        )[:, -k_eff:][:, ::-1]

        top_scores = np.take_along_axis(
            ranking,
            top_indices,
            axis=1,
        )

        top_spectra = [[reference_spectra[idx] for idx in row] for row in top_indices]

        return top_spectra, top_scores, top_indices

    # ============================================================
    # Build compound -> spectrum indices mapping
    # ============================================================

    compound_to_indices = {}

    for ref_idx, spectrum in enumerate(reference_spectra):
        smiles = spectrum.params.get("smiles")

        smiles = canonicalize_smiles(smiles)

        if smiles is None:
            # Skip spectra without a valid compound identity.
            continue

        if smiles not in compound_to_indices:
            compound_to_indices[smiles] = []

        compound_to_indices[smiles].append(ref_idx)

    compound_groups = list(compound_to_indices.values())

    n_compounds = len(compound_groups)

    if n_compounds < k:
        raise ValueError(
            f"Only {n_compounds} unique compounds were found, but k={k} was requested."
        )

    print(
        f"Ranking {n_compounds} unique compounds from {n_references} reference spectra."
    )

    # ============================================================
    # Results
    # ============================================================

    all_top_indices = []
    all_top_scores = []
    all_top_spectra = []

    # ============================================================
    # Process every query
    # ============================================================

    for query_idx in range(n_queries):
        query_ranking = ranking[query_idx]

        compound_median_scores = np.empty(
            n_compounds,
            dtype=float,
        )

        compound_best_indices = np.empty(
            n_compounds,
            dtype=np.int64,
        )

        # --------------------------------------------------------
        # Aggregate spectra belonging to each compound
        # --------------------------------------------------------

        for compound_idx, spectrum_indices in enumerate(compound_groups):
            spectrum_indices = np.asarray(
                spectrum_indices,
                dtype=np.int64,
            )

            scores = query_ranking[spectrum_indices]

            # Compound score:
            # robust against compounds having many spectra.
            compound_median_scores[compound_idx] = np.nanmedian(scores)

            # Representative spectrum:
            # highest individually ranked spectrum for this compound.
            best_local_idx = np.nanargmax(scores)

            compound_best_indices[compound_idx] = spectrum_indices[best_local_idx]

        # --------------------------------------------------------
        # Rank compounds by MEDIAN score
        # Higher AnalogDiscovery ranking = better.
        # --------------------------------------------------------

        best_compound_indices = np.argsort(compound_median_scores)[-k:][::-1]

        # Compound-level scores used for retrieval
        selected_scores = compound_median_scores[best_compound_indices]

        # Spectrum representing each selected compound
        selected_reference_indices = compound_best_indices[best_compound_indices]

        selected_spectra = [
            reference_spectra[idx] for idx in selected_reference_indices
        ]

        all_top_scores.append(selected_scores)
        all_top_indices.append(selected_reference_indices)
        all_top_spectra.append(selected_spectra)

    # ============================================================
    # Convert to arrays
    # ============================================================

    top_scores = np.asarray(
        all_top_scores,
        dtype=float,
    )

    top_indices = np.asarray(
        all_top_indices,
        dtype=np.int64,
    )

    top_spectra = all_top_spectra

    return top_spectra, top_scores, top_indices


def get_top_k_candidates(ranking, reference_spectra, k=10, unique_compounds=True):

    # select first ranking 100
    k_100 = 100
    top_indices = np.argsort(ranking, axis=1)[:, -k_100:][:, ::-1]
    top_scores = np.take_along_axis(ranking, top_indices, axis=1)
    top_spectra = [[reference_spectra[j] for j in row] for row in top_indices]

    return top_spectra, top_scores, top_indices


def get_spectrum_smiles(spectrum, default=None):
    """Safely extract a SMILES string from a spectrum object."""
    params = getattr(spectrum, "params", {}) or {}
    metadata = getattr(spectrum, "metadata", {}) or {}

    for key in ("smiles", "SMILES", "canonical_smiles", "canonicalsmiles"):
        value = params.get(key, metadata.get(key, None))
        if value is not None:
            return str(value)

    value = getattr(spectrum, "smiles", None)
    if value is not None:
        return str(value)

    return default


def build_top_k_smiles_matches(query_spectra, top_spectra, top_scores, top_indices):
    """Create a serializable list with query SMILES and its top-k match SMILES.
































































    Output format:
    [
        {
            "query_index": 0,
            "query_smiles": "...",
            "matches": [
                {"rank": 1, "reference_index": 123, "match_smiles": "...", "score": 0.99},
                ...
            ],
        },
        ...
    ]
    """
    rows = []

    for query_index, (
        query_spectrum,
        retrieved_group,
        score_group,
        index_group,
    ) in enumerate(zip(query_spectra, top_spectra, top_scores, top_indices)):
        matches = []
        for rank, (retrieved_spectrum, score, reference_index) in enumerate(
            zip(retrieved_group, score_group, index_group),
            start=1,
        ):
            matches.append(
                {
                    "rank": int(rank),
                    "reference_index": int(reference_index),
                    "match_smiles": get_spectrum_smiles(retrieved_spectrum),
                    "score": float(score) if np.isfinite(score) else np.nan,
                }
            )

        rows.append(
            {
                "query_index": int(query_index),
                "query_smiles": get_spectrum_smiles(query_spectrum),
                "matches": matches,
            }
        )

    return rows


def save_simba_top10_smiles_tsv(
    simba_top10_smiles_matches, output_pickle_file=OUTPUT_PICKLE_FILE
):
    """Also save SIMBA top-10 query/match SMILES as a TSV next to the pickle."""
    output_tsv_file = (
        os.path.splitext(output_pickle_file)[0] + "_simba_top10_smiles_matches.tsv"
    )
    os.makedirs(os.path.dirname(output_tsv_file) or ".", exist_ok=True)

    with open(output_tsv_file, "w") as f:
        f.write(
            "query_index\tquery_smiles\trank\treference_index\tmatch_smiles\tsimba_score\n"
        )
        for row in simba_top10_smiles_matches:
            query_index = row["query_index"]
            query_smiles = row["query_smiles"]
            for match in row["matches"]:
                f.write(
                    f"{query_index}\t{query_smiles}\t{match['rank']}\t"
                    f"{match['reference_index']}\t{match['match_smiles']}\t{match['score']}\n"
                )

    return output_tsv_file


def score_simba(query_spectra, reference_spectra):
    if simba_model is None:
        raise RuntimeError(
            "SIMBA model was not initialized. Include 'simba' in SCORING_METHODS and rerun the notebook."
        )

    sim_ed, sim_mces = simba_model.predict(query_spectra, reference_spectra)
    ranking = AnalogDiscovery.compute_ranking(sim_mces, sim_ed)
    return {
        "ranking": ranking,
        "sim_ed": sim_ed,
        "sim_mces": sim_mces,
    }


def score_simba_new_ranking(query_spectra, reference_spectra):
    if simba_model is None:
        raise RuntimeError(
            "SIMBA model was not initialized. Include 'simba' in "
            "SCORING_METHODS and rerun the notebook."
        )

    sim_ed, sim_mces = simba_model.predict(
        query_spectra,
        reference_spectra,
    )

    # The model outputs floating-point predictions, but MCES and edit
    # distance are discrete quantities.
    sim_ed_integer = np.rint(sim_ed).astype(int)
    sim_mces_integer = np.rint(sim_mces).astype(int)

    query_precursor_mz = np.asarray(
        [spectrum.precursor_mz for spectrum in query_spectra],
        dtype=float,
    )

    reference_precursor_mz = np.asarray(
        [spectrum.precursor_mz for spectrum in reference_spectra],
        dtype=float,
    )

    # Shape: (n_queries, n_references)
    precursor_mz_differences = np.abs(
        query_precursor_mz[:, np.newaxis] - reference_precursor_mz[np.newaxis, :]
    )

    ranking = AnalogDiscovery.compute_ranking_with_precursor_mz(
        similarities_mces=sim_mces_integer,
        similarities_ed=sim_ed_integer,
        precursor_mz_differences=precursor_mz_differences,
    )

    return {
        "ranking": ranking,
        "sim_ed": sim_ed_integer,
        "sim_mces": sim_mces_integer,
        "sim_ed_raw": sim_ed,
        "sim_mces_raw": sim_mces,
        "precursor_mz_difference": precursor_mz_differences,
    }


def score_modified_cosine_matrix(query_spectra, reference_spectra):
    if ModifiedCosine is None:
        raise ImportError(
            "matchms is required for modified_cosine. Install with: pip install matchms"
        )

    modified_cosine = ModifiedCosine(
        tolerance=FRAGMENT_TOLERANCE,
        mz_power=0.0,
        intensity_power=0.5,
    )

    query_matchms = [
        to_matchms_spectrum(s)
        for s in tqdm(query_spectra, desc="Converting query spectra")
    ]
    reference_matchms = [
        to_matchms_spectrum(s)
        for s in tqdm(reference_spectra, desc="Converting reference spectra")
    ]

    n_query = len(query_matchms)
    n_reference = len(reference_matchms)
    ranking = np.zeros((n_query, n_reference), dtype=np.float32)
    n_matching_peaks = np.zeros((n_query, n_reference), dtype=np.int16)

    for i, q in enumerate(
        tqdm(query_matchms, desc="Modified cosine scoring query spectra")
    ):
        for j, r in enumerate(reference_matchms):
            ranking[i, j], n_matching_peaks[i, j] = score_modified_cosine(
                q, r, modified_cosine
            )

    return {
        "ranking": ranking,
        "n_matching_peaks": n_matching_peaks,
        "fragment_tolerance": FRAGMENT_TOLERANCE,
        "precursor_tolerance": PRECURSOR_TOLERANCE,
        "min_matched_peaks": MIN_MATCHED_PEAKS,
    }


from rdkit.Chem import rdRascalMCES


class MCES:
    @staticmethod
    def calculate_mces_sim(smiles1, smiles2, similarity_threshold=0.0):
        ad1 = Chem.MolFromSmiles(smiles1)
        ad2 = Chem.MolFromSmiles(smiles2)

        if ad1 is None or ad2 is None:
            return None

        opts = rdRascalMCES.RascalOptions()
        opts.similarityThreshold = similarity_threshold
        opts.returnEmptyMCES = True
        opts.timeout = 10
        results = rdRascalMCES.FindMCES(ad1, ad2, opts)

        if not results:
            return None

        result = results[0]

        # Rejected by Tier 1
        if result.tier1Sim < similarity_threshold:
            return result.tier1Sim  # or similarity_threshold

        # Rejected by Tier 2
        if result.tier2Sim < similarity_threshold:
            return result.tier2Sim  # or similarity_threshold

        # MCES was calculated
        if result.timedOut:
            return None  # Not guaranteed to be exact

        return result.similarity


import numpy as np


def safe_mces_sim(smiles1, smiles2, default=np.nan):
    if smiles1 is None or smiles2 is None:
        return default

    mol1 = Chem.MolFromSmiles(str(smiles1))
    mol2 = Chem.MolFromSmiles(str(smiles2))

    if mol1 is None or mol2 is None:
        print("Invalid SMILES:", smiles1, smiles2)
        return default

    try:
        return MCES.calculate_mces_sim(smiles1, smiles2)
    except Exception as e:
        print("MCES failed:", smiles1, smiles2, e)
        return default


def compute_norm_mces_distances_for_method(
    method_name,
    method_result,
    query_spectra,
):
    """Compute best normalized MCES distance per query for one retrieval method.
































































    For each query, we evaluate the method's top-k retrieved spectra using MCES
    similarity, select the retrieved candidate with the highest MCES similarity,
    and convert it to a normalized distance as 1 - similarity.
    """
    top_retrieved_spectra = method_result["spectrums_k_retrieved"]

    mces_k_retrieved = [
        [
            safe_mces_sim(
                retrieved_spectrum.params.get("smiles"),
                query_spectrum.params.get("smiles"),
            )
            for retrieved_spectrum in retrieved_group
        ]
        for retrieved_group, query_spectrum in tqdm(
            zip(top_retrieved_spectra, query_spectra),
            total=len(query_spectra),
            desc=f"Computing MCES for {method_name}",
        )
    ]

    best_indexes = []
    best_mces_sims = []
    norm_mces_distances = []

    for mces_group in mces_k_retrieved:
        values = np.asarray(mces_group, dtype=float)
        valid = np.isfinite(values)

        if not np.any(valid):
            best_indexes.append(None)
            best_mces_sims.append(np.nan)
            norm_mces_distances.append(np.nan)
            continue

        valid_positions = np.where(valid)[0]
        best_position = valid_positions[np.argmax(values[valid])]
        best_sim = float(values[best_position])

        best_indexes.append(int(best_position))
        best_mces_sims.append(best_sim)
        norm_mces_distances.append(1.0 - best_sim)

    norm_mces_distances = np.asarray(norm_mces_distances, dtype=float)

    return {
        "mces_k_retrieved": mces_k_retrieved,
        "best_indexes": best_indexes,
        "best_mces_sims": best_mces_sims,
        "norm_mces_distances": norm_mces_distances,
        "n_valid": int(np.isfinite(norm_mces_distances).sum()),
    }


# Score each method once; restrict eligible spectra BEFORE compound aggregation.
from functools import lru_cache


safe_mces_sim = lru_cache(maxsize=100000)(safe_mces_sim)
ADDUCT_ANALYSES = (
    "all_adducts",
    "same_adduct",
    "different_adduct",
    "non_protonated_to_protonated",
)
query_adducts = [original_adducts[id(s)] for s in all_spectrums_query]
reference_adducts = np.array(
    [original_adducts[id(s)] for s in all_spectrums_reference], dtype=object
)
compound_groups = {}
for i, spectrum in enumerate(all_spectrums_reference):
    key = (
        canonicalize_smiles(get_spectrum_smiles(spectrum))
        if RETURN_UNIQUE_COMPOUNDS
        else i
    )
    if key is not None:
        compound_groups.setdefault(key, []).append(i)
groups = [np.asarray(v, dtype=int) for v in compound_groups.values()]


def retrieve(ranking, analysis, library_mask=None):
    top_spectra, top_scores, top_indices, counts = [], [], [], []
    for row, adduct in zip(ranking, query_adducts):
        eligible = np.isfinite(row)
        if library_mask is not None:
            eligible &= library_mask
        if analysis != "all_adducts":
            eligible &= (reference_adducts != None) & (adduct is not None)
            if analysis == "non_protonated_to_protonated":
                eligible &= (adduct != "[M+H]+") & (reference_adducts == "[M+H]+")
            else:
                eligible &= (
                    (reference_adducts == adduct)
                    if analysis == "same_adduct"
                    else (reference_adducts != adduct)
                )
        counts.append(int(eligible.sum()))
        candidates = []
        for group in groups:
            idx = group[eligible[group]]
            if idx.size:
                scores = row[idx]
                candidates.append(
                    (float(np.median(scores)), int(idx[np.argmax(scores)]))
                )
        candidates.sort(key=lambda x: x[0], reverse=True)
        selected = candidates[:TOP_K]
        top_scores.append(np.array([x[0] for x in selected], dtype=float))
        top_indices.append(np.array([x[1] for x in selected], dtype=int))
        top_spectra.append([all_spectrums_reference[x[1]] for x in selected])
    return {
        "spectrums_k_retrieved": top_spectra,
        "sim_k_retrieved": top_scores,
        "arg_max_k10": top_indices,
        "eligible_reference_counts": counts,
        "retrieved_counts": [len(x) for x in top_indices],
    }


# Fixed library subsets shared by all methods; balanced by spectrum count.
DENSIFICATION_LABELS = {
    "full": "All adducts",
    "protonated": "[M+H]+ only",
    "balanced": "Balanced",
    "size_matched_h": "Size-matched [M+H]+",
}


def build_densification_libraries(adducts, seed):
    adducts = np.asarray(adducts, dtype=object)
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(adducts == a) for a in ("[M+H]+", "[M-H]-", "[M+Na]+")]
    k = min(*(len(x) for x in pools), len(pools[0]) // 3)
    if k < 1:
        raise ValueError(
            "Densification requires all three adducts and at least three protonated references; increase sample size."
        )

    def mask(indices):
        out = np.zeros(len(adducts), dtype=bool)
        out[indices] = True
        return out

    return {
        "full": np.ones(len(adducts), dtype=bool),
        "protonated": mask(pools[0]),
        "balanced": mask(
            np.concatenate([rng.choice(x, k, replace=False) for x in pools])
        ),
        "size_matched_h": mask(rng.choice(pools[0], 3 * k, replace=False)),
    }


combined_results = {
    "query_spectra": all_spectrums_query,
    "query_adducts": query_adducts,
    "reference_adducts": reference_adducts,
    "scoring_methods": SCORING_METHODS,
    "top_k": TOP_K,
    "model_checkpoints": {
        "simba_baseline": baseline_model_location,
        "simba_metadata": model_location,
    },
    "n_query_spectra": len(all_spectrums_query),
    "n_reference_spectra": len(all_spectrums_reference),
    "fast_mode": FAST_MODE,
    "random_seed": RANDOM_SEED,
    "results_by_method": {},
    "results_by_analysis": {a: {} for a in ADDUCT_ANALYSES},
}


def save_results():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_PICKLE_FILE + ".tmp", "wb") as f:
        pickle.dump(combined_results, f)
    os.replace(OUTPUT_PICKLE_FILE + ".tmp", OUTPUT_PICKLE_FILE)


if args.library_densification:
    densification_masks = build_densification_libraries(reference_adducts, RANDOM_SEED)
    densification_queries = np.array(
        [a is not None and a != "[M+H]+" for a in query_adducts]
    )
    if not densification_queries.any():
        raise ValueError("No known non-protonated queries for densification")
    combined_results["densification"] = {
        "libraries": {},
        "threshold": NORMALIZED_MCES_THRESHOLD,
        "query_indices": np.flatnonzero(densification_queries),
        "results": {},
    }
    for key, mask in densification_masks.items():
        combined_results["densification"]["libraries"][key] = {
            "indices": np.flatnonzero(mask),
            "n_spectra": int(mask.sum()),
            "n_compounds": sum(bool(mask[g].any()) for g in groups),
            "adduct_counts": {
                str(a): int(np.sum(reference_adducts[mask] == a))
                for a in set(reference_adducts[mask])
            },
        }


# Resume disabled for this new output schema to avoid mixing incompatible samples.
if RESUME_FROM_EXISTING_PICKLE:
    raise ValueError("Resume is not supported for adduct analysis")
for method in SCORING_METHODS:
    if method in ("simba_baseline", "simba_metadata"):
        checkpoint, model_cfg = (
            (baseline_model_location, baseline_cfg)
            if method == "simba_baseline"
            else (model_location, cfg)
        )
        print(f"Loading {method}: {checkpoint}")
        simba_model = Simba(
            checkpoint,
            config=copy.deepcopy(model_cfg),
            device="cpu",
            cache_embeddings=True,
        )
        result = (score_simba_new_ranking if USE_NEW_RANKING else score_simba)(
            all_spectrums_query, all_spectrums_reference
        )
        simba_model = None
    else:
        result = score_modified_cosine_matrix(
            all_spectrums_query, all_spectrums_reference
        )
    ranking = np.asarray(result["ranking"])
    for analysis in ADDUCT_ANALYSES:
        retrieval = retrieve(ranking, analysis)
        evaluation = compute_norm_mces_distances_for_method(
            f"{method}/{analysis}", retrieval, all_spectrums_query
        )
        retrieval.update(evaluation)
        if method in ("simba_baseline", "simba_metadata"):
            matches = build_top_k_smiles_matches(
                all_spectrums_query,
                retrieval["spectrums_k_retrieved"],
                retrieval["sim_k_retrieved"],
                retrieval["arg_max_k10"],
            )
            retrieval["top10_smiles_matches"] = matches
            retrieval["top10_smiles_matches_tsv_file"] = save_simba_top10_smiles_tsv(
                matches,
                os.path.splitext(OUTPUT_PICKLE_FILE)[0]
                + "_"
                + analysis
                + "_"
                + method
                + ".pkl",
            )
        combined_results["results_by_analysis"][analysis][method] = retrieval
        values = evaluation["norm_mces_distances"]
        print(
            f"{method}/{analysis}: valid={evaluation['n_valid']}/{len(values)}, median={np.nanmedian(values) if np.isfinite(values).any() else np.nan:.4f}"
        )
    if args.library_densification:
        d = combined_results["densification"]
        for key, mask in densification_masks.items():
            if key in ("full", "protonated"):
                existing = combined_results["results_by_analysis"][
                    "all_adducts" if key == "full" else "non_protonated_to_protonated"
                ][method]
                values = np.asarray(existing["norm_mces_distances"])[
                    densification_queries
                ]
            else:
                retrieval = retrieve(
                    ranking,
                    "non_protonated_to_protonated"
                    if key == "size_matched_h"
                    else "all_adducts",
                    library_mask=mask,
                )
                subset = {
                    "spectrums_k_retrieved": [
                        v
                        for v, keep in zip(
                            retrieval["spectrums_k_retrieved"], densification_queries
                        )
                        if keep
                    ]
                }
                queries = [
                    q
                    for q, keep in zip(all_spectrums_query, densification_queries)
                    if keep
                ]
                values = compute_norm_mces_distances_for_method(
                    f"{method}/{key}", subset, queries
                )["norm_mces_distances"]
            d["results"].setdefault(key, {})[method] = values
    result.update(combined_results["results_by_analysis"]["all_adducts"][method])
    combined_results["results_by_method"][method] = result
    save_results()


# Figure 4 plotting
import csv
from pathlib import Path


PANELS = [
    ("same_adduct", "Same-adduct retrieval", "Matching precursor adduct"),
    ("different_adduct", "Cross-adduct retrieval", "Different precursor adduct"),
    ("all_adducts", "Unrestricted retrieval", "All precursor adducts"),
    (
        "non_protonated_to_protonated",
        "Non-protonated queries",
        "Reference: [M+H]+ only",
    ),
]
METHODS = [
    ("modified_cosine", "Modified cosine", "#8c8c8c"),
    ("simba_baseline", "SIMBA baseline", "#e49b47"),
    ("simba_metadata", "SIMBA metadata", "#3478aa"),
]


def plot_figure4(results, output, paired_only=False, show=False):
    METHODS = [m for m in globals()["METHODS"] if m[0] in results["scoring_methods"]]
    n = len(results["query_spectra"])
    top_k = results["top_k"]
    arrays = {}
    for condition, _, _ in PANELS:
        for method, _, _ in METHODS:
            try:
                values = np.asarray(
                    results["results_by_analysis"][condition][method][
                        "norm_mces_distances"
                    ],
                    dtype=float,
                )
            except KeyError as exc:
                raise KeyError(
                    f"Missing completed evaluation: {condition}/{method}"
                ) from exc
            if values.shape != (n,):
                raise ValueError(
                    f"Unexpected shape for {condition}/{method}: {values.shape}; expected {(n,)}"
                )
            arrays[condition, method] = values
    common = {
        c: np.logical_and.reduce([np.isfinite(arrays[c, m]) for m, _, _ in METHODS])
        for c, _, _ in PANELS
    }
    if paired_only and not any(v.any() for v in common.values()):
        raise ValueError("No queries have valid MCES distances in any panel.")
    print(
        "Common valid queries per panel:", {c: int(v.sum()) for c, v in common.items()}
    )
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.2), sharey=True)
    summary = []
    for i, (ax, (condition, title, subtitle)) in enumerate(zip(axes, PANELS)):
        labels = []
        denominator = (
            sum(a is not None and a != "[M+H]+" for a in results["query_adducts"])
            if condition == "non_protonated_to_protonated"
            else n
        )
        for pos, (method, label, color) in enumerate(METHODS, 1):
            raw = arrays[condition, method]
            valid = np.isfinite(raw)
            values = raw[valid & common[condition]] if paired_only else raw[valid]
            labels.append(f"{label}\n(n={len(values)})")
            if len(values) >= 2 and np.ptp(values) > 0:
                violin = ax.violinplot(
                    [values], positions=[pos], widths=0.78, showextrema=False
                )
                for body in violin["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor("black")
                    body.set_alpha(0.8)
                    body.set_linewidth(0.8)
            elif len(values):
                ax.scatter([pos], [values[0]], color=color, zorder=4)
            if len(values):
                ax.boxplot(
                    [values],
                    positions=[pos],
                    widths=0.16,
                    showfliers=False,
                    patch_artist=True,
                    boxprops={"facecolor": "white", "edgecolor": "black"},
                    medianprops={"color": "black", "linewidth": 1.6},
                )
            else:
                ax.text(
                    pos, 0.5, "No valid data", ha="center", rotation=90, color="gray"
                )
            row = dict(
                condition=condition,
                method=method,
                total_queries=denominator,
                valid_queries=int(valid.sum()),
                coverage=float(valid.sum() / denominator) if denominator else np.nan,
                plotted_queries=len(values),
                median=float(np.median(values)) if len(values) else np.nan,
                mean=float(np.mean(values)) if len(values) else np.nan,
            )
            summary.append(row)
            print(row)
        ax.set_xticks(np.arange(1, len(METHODS) + 1), labels, fontsize=9)
        ax.set_xlim(0.45, len(METHODS) + 0.55)
        ax.set_ylim(0, 1)
        ax.set_title(f"({chr(97 + i)}) {title}\n{subtitle}", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Normalized MCES distance")
    fig.suptitle(f"Cross-adduct analog search: top-{top_k} retrieval", fontsize=14)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    # Coverage complements conditional distance distributions; MCES failures also reduce this rate.
    fig2, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(PANELS))
    for j, (method, label, color) in enumerate(METHODS):
        rates = [
            100
            * np.isfinite(arrays[c, method]).sum()
            / max(
                1,
                sum(a is not None and a != "[M+H]+" for a in results["query_adducts"])
                if c == "non_protonated_to_protonated"
                else n,
            )
            for c, _, _ in PANELS
        ]
        bars = ax.bar(
            x + (j - (len(METHODS) - 1) / 2) * 0.25,
            rates,
            width=0.25,
            label=label,
            color=color,
        )
        ax.bar_label(bars, fmt="%.1f%%", fontsize=9)
    ax.set_xticks(x, ["Same adduct", "Cross adduct", "Unrestricted", "Non-H → H"])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Queries with valid MCES result (%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig2.tight_layout()
    fig2.savefig(
        output.with_name(output.stem + "_coverage.png"), dpi=300, bbox_inches="tight"
    )
    with output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    if show:
        plt.show()
    plt.close("all")
    print(f"Saved figure and summary to {output.parent}")

    return output


def plot_densification(results, output, simulated=False):
    d = results["densification"]
    methods = [m for m in METHODS if m[0] in results["scoring_methods"]]
    keys = list(DENSIFICATION_LABELS)
    n = len(d["query_indices"])
    threshold = d["threshold"]
    if not n:
        raise ValueError("No eligible queries")
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(keys))
    width = 0.72 / len(methods)
    rows = []
    for j, (method, label, color) in enumerate(methods):
        rates = []
        for key in keys:
            v = np.asarray(d["results"][key][method], dtype=float)
            if v.shape != (n,):
                raise ValueError("Densification query alignment mismatch")
            recovered = int(np.sum(np.isfinite(v) & (v <= threshold)))
            rate = 100 * recovered / n
            rates.append(rate)
            rows.append(
                dict(
                    library=key,
                    method=method,
                    threshold=threshold,
                    n_queries=n,
                    n_valid=int(np.isfinite(v).sum()),
                    n_recovered=recovered,
                    recovery_pct=rate,
                    n_spectra=d["libraries"][key]["n_spectra"],
                    n_compounds=d["libraries"][key]["n_compounds"],
                )
            )
        bars = ax.bar(
            x + (j - (len(methods) - 1) / 2) * width,
            rates,
            width=width,
            color=color,
            label=label,
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xticks(
        x,
        [
            DENSIFICATION_LABELS[k] + f"\n{d['libraries'][k]['n_spectra']:,} spectra"
            for k in keys
        ],
    )
    ax.set_ylim(0, 115)
    ax.set_ylabel("Queries with a close structural analog (%)")
    ax.set_title(
        ("SIMULATED — " if simulated else "")
        + "Structural analog recovery across restricted reference libraries\n"
        + f"Non-protonated queries (n={n}); top-{results['top_k']}; normalized MCES ≤ {threshold:.2f}"
    )
    ax.legend(frameon=False, loc="upper center", ncol=len(methods))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".png", ".svg"):
        fig.savefig(output.with_suffix(ext), dpi=300, bbox_inches="tight")
    plt.close(fig)
    with output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


output = Path(OUTPUT_PICKLE_FILE).with_suffix("")
output = output.with_name(
    output.name + "_figure4" + ("_paired" if args.paired_only else "") + ".png"
)
plot_figure4(combined_results, output, paired_only=args.paired_only, show=args.show)
combined_results["norm_mces_violin_boxplot_file"] = str(output)
combined_results["figure4_summary_file"] = str(output.with_suffix(".csv"))
save_results()


if args.library_densification:
    plot_densification(
        combined_results, output.with_name(output.stem + "_library_densification")
    )
