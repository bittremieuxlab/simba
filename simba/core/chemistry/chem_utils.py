import re as _re


ADDUCT_TO_MASS = {
    "[M+3H]3+": 1.007276 * 3,
    "[M+2H+Na]3+": 8.334590 * 3,
    "[M+H+2Na]3+": 15.6619050 * 3,
    "[M+3Na]3+": 22.989218 * 3,
    "[M+2H]2+": 1.007276 * 2,
    "[M+H+NH4]2+": 9.520550 * 2,
    "[M+H+Na]2+": 11.998247 * 2,
    "[M+H+K]2+": 19.985217 * 2,
    "[M+ACN+2H]2+": 21.520550 * 2,
    "[M+2Na]2+": 22.989218 * 2,
    "[M+2ACN+2H]2+": 42.033823 * 2,
    "[M+3ACN+2H]2+": 62.547097 * 2,
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.033823,
    "[M+Na]+": 22.989218,
    "[M+CH3OH+H]+": 33.033489,
    "[M+K]+": 38.963158,
    "[M+ACN+H]+": 42.033823,
    "[M+2Na-H]+": 44.971160,
    "[M+IsoProp+H]+": 61.06534,
    "[M+ACN+Na]+": 64.015765,
    "[M+2K-H]+": 76.919040,
    "[M+DMSO+H]+": 79.02122,
    "[M+2ACN+H]+": 83.060370,
    "[M+IsoProp+Na+H]+": 84.05511,
    "[M-H2O+H]+": -18.010565 + 1.007276,
    "[M-H4O2+H]+": -18.010565 * 2 + 1.007276,
    "[2M+H]+": 1.007276,
    "[2M+NH4]+": 18.033823,
    "[2M+Na]+": 22.989218,
    "[2M+K]+": 38.963158,
    "[2M+ACN+H]+": 42.033823,
    "[2M+ACN+Na]+": 64.015765,
    "[M]+": 0.0,
    "[M-3H]3-": -1.007276 * 3,
    "[M-2H]2-": -1.007276 * 2,
    "[M-H2O-H]-": -19.01839,
    "[M-H]-": -1.007276,
    "[M+Na-2H]-": 20.974666,
    "[M+Cl]-": 34.969402,
    "[M+K-2H]-": 36.948606,
    "[M+FA-H]-": 44.998201,
    "[M+Hac-H]-": 59.013851,
    "[M+Br]-": 78.918885,
    "[M+TFA-H]-": 112.985586,
    "[2M-H]-": -1.007276,
    "[2M+FA-H]-": 44.998201,
    "[2M+Hac-H]-": 59.013851,
    "[3M-H]-": -1.007276,
}


def ion_to_mass(adduct: str) -> float:
    """
    Convert an adduct string to its corresponding mass.

    Parameters
    ----------
    adduct : str
        The adduct string to convert.

    Returns
    -------
    float
        The mass corresponding to the adduct. Returns None if the adduct is not found.
    """
    return ADDUCT_TO_MASS.get(adduct)


# ---------------------------------------------------------------------------
# Adduct parsing: m/z = (n * M + delta) / |z|
# ---------------------------------------------------------------------------
ELECTRON_MASS = 0.000548579909

# Monoisotopic masses of the elements that appear in adduct notations.
_ELEMENT_MASS = {
    "H": 1.00782503207,
    "C": 12.0,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "F": 18.99840322,
    "Na": 22.9897692809,
    "P": 30.97376163,
    "S": 31.97207100,
    "Cl": 34.96885268,
    "K": 38.96370668,
    "Br": 78.9183371,
    "I": 126.904473,
    "Li": 7.01600455,
}

# Abbreviations used in adduct names, as neutral formulas.
_ADDUCT_GROUPS = {
    "ACN": "C2H3N",
    "FA": "CH2O2",
    "HAC": "C2H4O2",
    "TFA": "C2HF3O2",
    "DMSO": "C2H6OS",
    "ISOPROP": "C3H8O",
    "MEOH": "CH4O",
}

_FORMULA_TOKEN = _re.compile(r"([A-Z][a-z]?)(\d*)")
_ADDUCT_RE = _re.compile(r"^\[(\d*)M((?:[+-]\d*[A-Za-z][A-Za-z0-9]*)*)\](\d*)([+-])$")
_TERM_RE = _re.compile(r"([+-])(\d*)([A-Za-z][A-Za-z0-9]*)")


def formula_mass(formula: str):
    """Monoisotopic mass of a simple formula (e.g. 'C2H3N'), or None if unparsable."""
    group = _ADDUCT_GROUPS.get(formula.upper())
    if group is not None:
        formula = group
    pos, mass = 0, 0.0
    for match in _FORMULA_TOKEN.finditer(formula):
        if match.start() != pos or match.group(1) not in _ELEMENT_MASS:
            return None
        mass += _ELEMENT_MASS[match.group(1)] * int(match.group(2) or 1)
        pos = match.end()
    return mass if pos == len(formula) and pos > 0 else None


def parse_adduct(adduct: str):
    """Parse an adduct such as '[2M+H]+' or '[M+ACN+2H]2+'.

    Returns:
        tuple | None: (n_molecules, delta_mass, charge), where charge is signed and
        delta_mass is the mass added to n*M (electrons included), so that
        precursor m/z = (n * M + delta) / |charge|. None if the string cannot be parsed.
    """
    if adduct is None:
        return None
    match = _ADDUCT_RE.match("".join(str(adduct).split()))
    if match is None:
        return None
    n_str, terms, z_str, sign = match.groups()
    n_mol = int(n_str or 1)
    charge = int(z_str or 1) * (1 if sign == "+" else -1)
    delta = 0.0
    for term_sign, count, group in _TERM_RE.findall(terms):
        mass = formula_mass(group)
        if mass is None:
            return None
        delta += (1 if term_sign == "+" else -1) * int(count or 1) * mass
    delta -= charge * ELECTRON_MASS
    return n_mol, delta, charge
