import re

import pandas as pd

from simba.core.chemistry.chem_utils import ADDUCT_TO_MASS


ION_ACTIVATION = ["HCD", "CID"]
IONIZATION_METHODS = ["NSI", "ESI", "APCI"]




# Extra one-hot slot (appended after the ADDUCT_TO_MASS keys) for adducts that are
# present in the metadata but not in the vocabulary. Only used when the
# `adduct_unknown_token` flag is on, so all-zero keeps meaning "missing".
ADDUCT_UNKNOWN_TOKEN = "[unknown]"

_ADDUCT_KEYS = list(ADDUCT_TO_MASS.keys())
_ADDUCT_INDEX = {k: i for i, k in enumerate(_ADDUCT_KEYS)}
_ADDUCT_KEYS_LOWER = {k.lower(): k for k in _ADDUCT_KEYS}

# Spellings that cannot be resolved by case/bracket/charge rules alone.
ADDUCT_ALIASES = {
   "[M+H-H2O]+": "[M-H2O+H]+",
   "[M+H-2H2O]+": "[M-H4O2+H]+",
   "[M-2H2O+H]+": "[M-H4O2+H]+",
   "[M-H-H2O]-": "[M-H2O-H]-",
   "[M+HCOO]-": "[M+FA-H]-",
   "[M+CH3COO]-": "[M+Hac-H]-",
   "[M+CH3COOH-H]-": "[M+Hac-H]-",
   "[M+HCOOH-H]-": "[M+FA-H]-",
   "[2M+HCOO]-": "[2M+FA-H]-",
   "[2M+CH3COO]-": "[2M+Hac-H]-",
   "[M+CH3CN+H]+": "[M+ACN+H]+",
}
_ADDUCT_ALIASES_LOWER = {k.lower(): v for k, v in ADDUCT_ALIASES.items()}

_MISSING_ADDUCT_STRINGS = {"", "none", "nan", "null", "na", "n/a", "unknown", "?"}

_ADDUCT_PATTERN = re.compile(r"^\[?(?P<body>.+?)\]?(?P<n>\d*)(?P<sign>[+-])$")


def adduct_vocab_size(unknown_token: bool = False) -> int:
   """Width of the adduct one-hot vector (and number of adduct embeddings)."""
   return len(_ADDUCT_KEYS) + int(bool(unknown_token))


def _clean_adduct(adduct):
   if adduct is None:
      return ""
   return "".join(str(adduct).split())


def is_missing_adduct(adduct) -> bool:
   """True if the adduct field is absent/empty (as opposed to unrecognized)."""
   return _clean_adduct(adduct).lower() in _MISSING_ADDUCT_STRINGS


def normalize_adduct_name(adduct):
   """Map an adduct string to its ADDUCT_TO_MASS key.

   Handles case differences (``[M+HAc-H]-``), missing brackets (``M+``), a
   missing or explicit-1 charge count (``[M+2H]+`` -> ``[M+2H]2+``,
   ``[M+H]1+`` -> ``[M+H]+``) and the synonyms in ADDUCT_ALIASES.

   Returns:
       str | None: the vocabulary key, or None if missing or unresolvable.
   """
   value = _clean_adduct(adduct)
   if value.lower() in _MISSING_ADDUCT_STRINGS:
      return None
   if value in _ADDUCT_INDEX:
      return value
   lower = value.lower()
   if lower in _ADDUCT_ALIASES_LOWER:
      return _ADDUCT_ALIASES_LOWER[lower]
   if lower in _ADDUCT_KEYS_LOWER:
      return _ADDUCT_KEYS_LOWER[lower]

   match = _ADDUCT_PATTERN.match(value)
   if match is None:
      return None
   body, n, sign = match.group("body"), match.group("n"), match.group("sign")
   if n == "1":
      n = ""

   def lookup(count):
      cand = f"[{body}]{count}{sign}".lower()
      if cand in _ADDUCT_ALIASES_LOWER:
         return _ADDUCT_ALIASES_LOWER[cand]
      return _ADDUCT_KEYS_LOWER.get(cand)

   key = lookup(n)
   if key is not None:
      return key
   if n == "":
      # Charge count left out, e.g. "[M+2H]+": accept only an unambiguous match.
      hits = {k for k in (lookup("2"), lookup("3")) if k is not None}
      if len(hits) == 1:
         return hits.pop()
   return None


def resolve_adduct(adduct, normalize: bool = False):
   """Return (key, status) with status in {"known", "missing", "unknown"}."""
   if is_missing_adduct(adduct):
      return None, "missing"
   key = normalize_adduct_name(adduct) if normalize else _clean_adduct(adduct)
   if key in _ADDUCT_INDEX:
      return key, "known"
   return None, "unknown"


def encode_adduct_mass(
   adduct: str, normalize: bool = False, unknown_token: bool = False
):
   """Encode adduct as a one-hot vector over the ADDUCT_TO_MASS dictionary.


   Args:
       adduct: Adduct string (e.g., '[M+H]+')
       normalize: Map alternative spellings onto the vocabulary first
           (see normalize_adduct_name). Off reproduces the exact-match behaviour.
       unknown_token: Append an extra slot that is set for adducts that are
           present but not in the vocabulary.


   Returns:
       list: One-hot vector of length adduct_vocab_size(unknown_token). All zeros
       means missing (or unrecognized, when unknown_token is off).
   """
   vec = [0] * adduct_vocab_size(unknown_token)
   key, status = resolve_adduct(adduct, normalize=normalize)
   if status == "known":
      vec[_ADDUCT_INDEX[key]] = 1
   elif status == "unknown" and unknown_token:
      vec[-1] = 1
   return vec




def encode_adduct_one_hot(adduct: str):
   """Encode adduct string as one-hot vector.


   Args:
       adduct: Adduct string (e.g., '[M+H]+')


   Returns:
       list: One-hot encoded vector
   """
   adducts = ADDUCT_TO_MASS.keys()
   value = "" if adduct is None else "".join(str(adduct).split())
   return [1 if value == a else 0 for a in adducts]




def spectrum_adduct_status(spectrum, normalize: bool = False):
   """(key, status) for a spectrum, preferring the normalized attribute and
   falling back to the raw metadata. status is "known", "missing" or "unknown"."""
   sources = (
      getattr(spectrum, "adduct", None),
      (getattr(spectrum, "params", None) or {}).get("adduct"),
   )
   status = "missing"
   for raw in sources:
      key, st = resolve_adduct(raw, normalize=normalize)
      if st == "known":
         return key, st
      if st == "unknown":
         status = "unknown"
   return None, status


def encode_spectrum_adduct(
   spectrum, normalize: bool = False, unknown_token: bool = False
):
   """Prefer the normalized spectrum attribute; fall back to raw metadata."""
   vec = [0] * adduct_vocab_size(unknown_token)
   key, status = spectrum_adduct_status(spectrum, normalize=normalize)
   if status == "known":
      vec[_ADDUCT_INDEX[key]] = 1
   elif status == "unknown" and unknown_token:
      vec[-1] = 1
   return vec




def encode_ionmode(value):
   """Encode known polarity as +/-1 and missing or unknown polarity as 0."""
   value = str(value).strip().lower()
   if value in ("positive", "pos", "+"):
       return 1.0
   if value in ("negative", "neg", "-"):
       return -1.0
   return 0.0




def encode_ion_activation(ion_activation: str):
   """Encode ion activation method as one-hot vector.


   Args:
       ion_activation: Ion activation method (e.g., 'HCD')


   Returns:
       list: One-hot encoded vector
   """
   value = str(ion_activation).strip().upper()
   return [1 if value == ia else 0 for ia in ION_ACTIVATION]




def encode_ionization_method(ionization_method: str):
   """Encode ionization method as one-hot vector.


   Args:
       ionization_method: Ionization method (e.g., 'ESI')


   Returns:
       list: One-hot encoded vector
   """
   value = str(ionization_method).strip().upper()
   return [1 if value == im else 0 for im in IONIZATION_METHODS]




class OneHotEncoding:
   def __init__(self, adduct_file_path):
       self.df_adduct = self.load_adduct_info(adduct_file_path)


   # TODO: adduct to mass dict also in simba/chem_utils.py
   def load_adduct_info(self, path_adduct_csv):
       return pd.read_csv(path_adduct_csv, delimiter=";")


   ### obtain information for adduct handling based on adduct mass
   def encode_adduct(
       self,
       adduct_mass,
       ion_mode,
   ):
       """
       adduct_mass : float
           Target adduct mass (mass shift).
       ion_mode : str
           "positive" or "negative".
       df_adduct : pd.DataFrame
           DataFrame with columns:
           - 'Ion mode'
           - 'Mass' (adduct mass shift)
           - adduct_* columns (adduct_M, adduct_H, adduct_Na, ...)


       Returns
       -------
       list_adduct_elements : list[float or int]
           Values of all adduct_* columns (including adduct_M) for the closest adduct.
           The order is the column order in df_adduct.
       """


       # Keep only rows with the requested ion mode
       mask_mode = self.df_adduct["Ion mode"].str.lower() == ion_mode.lower()
       df_mode = self.df_adduct[mask_mode]


       if df_mode.empty:
           raise ValueError(f"No adducts found for ion mode: {ion_mode}")


       # Find the row whose 'Mass' is closest to the target adduct_mass
       idx_closest = (df_mode["Mass"] - adduct_mass).abs().idxmin()
       best_row = df_mode.loc[idx_closest]


       # All columns that encode adduct composition (including adduct_M)
       adduct_cols = [c for c in self.df_adduct.columns if c.startswith("adduct_")]


       # Extract their values as a list (you can cast to int if you prefer)
       list_adduct_elements = best_row[adduct_cols].tolist()


       return list_adduct_elements


   def encode_ion_activation(self, ion_activation):
       ion_activation_upper = ion_activation.upper() if ion_activation else ""
       return [1 if ion_activation_upper == ia else 0 for ia in ION_ACTIVATION]


   def encode_ionization_method(self, ionization_method):
       ionization_method_upper = ionization_method.upper() if ionization_method else ""
       return [1 if ionization_method_upper == im else 0 for im in IONIZATION_METHODS]








def adduct_options_from_cfg(cfg) -> dict:
   """Read the adduct-encoding flags from a Hydra/OmegaConf config.

   Missing keys default to False, i.e. the original exact-match encoding, so
   older configs and checkpoints behave as before.
   """
   from omegaconf import OmegaConf

   def flag(name):
      return bool(OmegaConf.select(cfg, f"model.features.{name}", default=False))

   return {
      "normalize_adduct_names": flag("normalize_adduct_names"),
      "adduct_unknown_token": flag("adduct_unknown_token"),
      "drop_unknown_adducts": flag("drop_unknown_adducts"),
      "use_adduct_mass": flag("use_adduct_mass"),
   }


# Adduct mass features: [neutral_mass, delta_mass, n_molecules, known].
# known = 0 (and all zeros) means the adduct is missing or cannot be parsed, so a
# genuine delta of 0 (e.g. [M]+) stays distinguishable from "missing".
ADDUCT_MASS_FEATURES = ("neutral_mass", "delta_mass", "n_molecules", "known")


def adduct_mass_info(adduct, precursor_mz):
   """Adduct mass features for one adduct string and precursor m/z.

   The neutral mass is M = (|z| * precursor_mz - delta) / n, with n, delta and z
   parsed from the adduct (after name normalization, so '[M+2H]+' is read as
   doubly charged). Unparsable adducts or a missing precursor m/z give zeros.
   """
   from simba.core.chemistry.chem_utils import parse_adduct

   zeros = [0.0] * len(ADDUCT_MASS_FEATURES)
   if is_missing_adduct(adduct):
      return zeros
   key = normalize_adduct_name(adduct)
   parsed = parse_adduct(key if key is not None else _clean_adduct(adduct))
   if parsed is None:
      return zeros
   n_mol, delta, charge = parsed
   try:
      mz = float(precursor_mz)
   except (TypeError, ValueError):
      return zeros
   if not (mz > 0):
      return zeros
   neutral = (abs(charge) * mz - delta) / n_mol
   return [neutral, delta, float(n_mol), 1.0]


def encode_spectrum_adduct_mass(spectrum):
   """adduct_mass_info for a spectrum, preferring the normalized attribute and
   falling back to the raw metadata (same source order as encode_spectrum_adduct)."""
   mz = getattr(spectrum, "precursor_mz", None)
   for raw in (
      getattr(spectrum, "adduct", None),
      (getattr(spectrum, "params", None) or {}).get("adduct"),
   ):
      info = adduct_mass_info(raw, mz)
      if info[-1]:
         return info
   return [0.0] * len(ADDUCT_MASS_FEATURES)


# ============================================================================
# Collision energy
# ============================================================================

# MGF keys that may hold the collision energy (pyteomics lower-cases param keys).
CE_KEYS = ("ce", "collision_energy", "collisionenergy")

_MISSING_CE_STRINGS = {"", "none", "nan", "null", "na", "n/a", "unknown", "?"}
_CE_NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")


def parse_ce(value) -> float:
   """Parse a collision energy into a float, or NaN when it is missing.

   Accepts numbers, numeric strings ("30", "32.5"), values with units
   ("35 eV", "NCE 30", "30%"), and stepped/ramped energies given as a range or
   a list ("20-40", "[20, 40]", "20,40,60", "20;40"), which are averaged.
   CE is never negative, so "-" is read as a range separator, not a sign.
   """
   if value is None:
      return float("nan")
   if isinstance(value, (int, float)):
      value = float(value)
      return value if value == value and value >= 0 else float("nan")
   if isinstance(value, (list, tuple)):
      parsed = [parse_ce(v) for v in value]
      parsed = [v for v in parsed if v == v]
      return sum(parsed) / len(parsed) if parsed else float("nan")
   text = str(value).strip()
   if text.lower() in _MISSING_CE_STRINGS:
      return float("nan")
   numbers = [float(n) for n in _CE_NUMBER.findall(text)]
   return sum(numbers) / len(numbers) if numbers else float("nan")


def raw_ce_from_params(params):
   """First non-missing collision energy among CE_KEYS in an MGF params dict."""
   params = params or {}
   for key in CE_KEYS:
      value = params.get(key)
      if value is not None and parse_ce(value) == parse_ce(value):
         return value
   return None


def spectrum_ce(spectrum) -> float:
   """Collision energy of a spectrum as a float (NaN if missing): the spectrum's
   `ce` attribute first, then the CE keys of its raw metadata."""
   value = parse_ce(getattr(spectrum, "ce", None))
   if value == value:
      return value
   return parse_ce(raw_ce_from_params(getattr(spectrum, "params", None)))


def ce_width(present_flag: bool = False) -> int:
   """Number of CE columns: [ce] or, with the presence flag, [ce, present]."""
   return 2 if present_flag else 1


def encode_ce(spectrum, present_flag: bool = False) -> list:
   """Encode a spectrum's CE as [ce] or [ce, present].

   Missing CE is 0. Without the presence flag a missing CE is indistinguishable
   from CE = 0 (the original behaviour); with it, present is 1 only for a parsed
   CE. Masking multiplies both columns by 0, so masked looks like missing.
   """
   value = spectrum_ce(spectrum)
   present = value == value
   ce = value if present else 0.0
   return [ce, float(present)] if present_flag else [ce]


def ce_options_from_cfg(cfg) -> dict:
   """Read the CE-encoding flags from a Hydra/OmegaConf config (missing = False)."""
   from omegaconf import OmegaConf

   return {
      "ce_present_flag": bool(
         OmegaConf.select(cfg, "model.features.ce_present_flag", default=False)
      ),
   }
