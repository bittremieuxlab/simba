import copy


import numpy as np


from simba.core.chemistry.tanimoto import Tanimoto
from simba.core.data.datasets.multitask_dataset import (
   CustomDatasetMultitasking,
)
from simba.core.data.encoding import (
   ION_ACTIVATION,
   IONIZATION_METHODS,
   ADDUCT_MASS_FEATURES,
   adduct_vocab_size,
   ce_width,
   encode_ce,
   encode_spectrum_adduct,
   encode_spectrum_adduct_mass,
   spectrum_adduct_status,
   encode_ionmode,
   encode_ion_activation,
   encode_ionization_method,
)
from simba.core.data.molecule_pairs import MoleculePairsOpt
from simba.core.data.preprocessor import Preprocessor
from simba.utils.binning import float_to_ordinal_class
from simba.utils.logger_setup import logger




class MultitaskDataBuilder:
   """
   Class for building the dataset for multitask learning.
   """


   @staticmethod
   def _drop_unknown_adduct_spectra(df_smiles, adduct_unknown):
       """Copy of df_smiles whose per-compound spectrum lists skip unknown adducts."""
       df_smiles = df_smiles.copy()
       n_dropped = 0
       n_kept_fallback = 0
       new_indexes = []
       for idxs in df_smiles["indexes"]:
           kept = [j for j in idxs if not adduct_unknown[j]]
           if kept:
               n_dropped += len(idxs) - len(kept)
               new_indexes.append(kept)
           else:
               n_kept_fallback += 1
               new_indexes.append(list(idxs))
       df_smiles["indexes"] = new_indexes
       logger.info(
           f"drop_unknown_adducts: {n_dropped} spectra with unknown adducts removed "
           f"({int(adduct_unknown.sum())} flagged); {n_kept_fallback} compounds kept "
           "their unknown-adduct spectra because they have no other spectra"
       )
       return df_smiles


   @staticmethod
   def from_molecule_pairs_to_dataset(
       molecule_pairs_input: MoleculePairsOpt,
       max_num_peaks: int,
       training: bool = False,  # shuffle the spectrum 0 and 1 for data augmentation
       n_classes: int = 6,
       use_fingerprints: bool = False,
       use_adduct: bool = False,
       use_ce: bool = False,
       use_ion_activation: bool = False,
       use_ion_method: bool = False,
       use_ion_mode: bool = False,
       mask_metadata: bool = True,
       normalize_adduct_names: bool = False,
       adduct_unknown_token: bool = False,
       drop_unknown_adducts: bool = False,
       use_adduct_mass: bool = False,
       ce_present_flag: bool = False,
   ) -> CustomDatasetMultitasking:
       """
       Load data from molecule pairs into a Pytorch dataset for multitask learning.
       Includes preprocessing of the spectra.


       Parameters
       ----------
       molecule_pairs_input: MoleculePairsOpt
           The molecule pairs to load into the dataset.
       max_num_peaks: int
           The maximum number of peaks in a spectrum. Other peaks will be removed.
       training: bool
           Dataset for training or not.
       n_classes: int
           Number of classes for edit distance.
       use_fingerprints: bool
           Use fingerprints or not.
       use_adduct: bool
           Use adduct information or not.
       use_ce: bool
           Use collision energy or not.
       normalize_adduct_names: bool
           Map alternative adduct spellings onto ADDUCT_TO_MASS keys.
       adduct_unknown_token: bool
           Encode adducts outside the vocabulary with an extra one-hot slot
           instead of all zeros (all zeros then only means missing).
       drop_unknown_adducts: bool
           Remove spectra whose adduct is present but outside the vocabulary from
           the spectra sampled for each compound. A compound whose spectra all
           have unknown adducts keeps them, so no pair is lost.
       use_adduct_mass: bool
           Add adduct mass features (neutral mass, mass shift, number of
           molecules, known flag); see encode_spectrum_adduct_mass.
       ce_present_flag: bool
           Add a second CE column that is 1 when the CE is known, so a missing
           CE is distinguishable from CE = 0; see encode_ce.


       Returns
       -------
       CustomDatasetMultitasking
           The Pytorch dataset.
       """
       # copy spectrums to avoid overwriting
       print(
           f"DEBUG: Size of incoming spectra: {len(molecule_pairs_input.original_spectra)}"
       )
       print(
           f"DEBUG: Size of pair distances: {molecule_pairs_input.pair_distances.shape}"
       )
       molecule_pairs = MoleculePairsOpt(
           original_spectra=[
               copy.copy(s) for s in molecule_pairs_input.original_spectra
           ],
           unique_spectra=molecule_pairs_input.spectra,
           df_smiles=molecule_pairs_input.df_smiles,
           pair_distances=molecule_pairs_input.pair_distances,
           extra_distances=molecule_pairs_input.extra_distances,
       )


       # Preprocess the spectra
       pp = Preprocessor()
       logger.info("Preprocess all spectra ...")
       molecule_pairs.original_spectra = pp.preprocess_all_spectra(
           molecule_pairs.original_spectra,
           max_num_peaks=max_num_peaks,
           training=training,
       )


       # Get the mz, intensity values and precursor data
       mz = np.zeros(
           (len(molecule_pairs.original_spectra), max_num_peaks),
           dtype=np.float32,
       )
       intensity = np.zeros(
           (len(molecule_pairs.original_spectra), max_num_peaks),
           dtype=np.float32,
       )
       precursor_mass = np.zeros(
           (len(molecule_pairs.original_spectra), 1), dtype=np.float32
       )
       precursor_charge = np.zeros(
           (len(molecule_pairs.original_spectra), 1), dtype=np.int32
       )
       ionmode = np.zeros((len(molecule_pairs.original_spectra), 1), dtype=np.float32)
       adduct = np.zeros(
           (
               len(molecule_pairs.original_spectra),
               adduct_vocab_size(adduct_unknown_token),
           ),
           dtype=np.float32,
       )
       adduct_unknown = np.zeros(len(molecule_pairs.original_spectra), dtype=bool)
       adduct_mass_info = np.zeros(
           (len(molecule_pairs.original_spectra), len(ADDUCT_MASS_FEATURES)),
           dtype=np.float32,
       )
       ce = np.zeros(
           (len(molecule_pairs.original_spectra), ce_width(ce_present_flag)),
           dtype=np.float32,
       )
       ia = np.zeros(
           (
               len(molecule_pairs.original_spectra),
               len(ION_ACTIVATION),
           ),
           dtype=np.int32,
       )
       im = np.zeros(
           (
               len(molecule_pairs.original_spectra),
               len(IONIZATION_METHODS),
           ),
           dtype=np.int32,
       )


       logger.info("Loading mz, intensity and precursor data ...")
       print(
           f"DEBUG: Size of original spectra loaded into CustomDataset {len(molecule_pairs.original_spectra)}"
       )
       for i, spec in enumerate(molecule_pairs.original_spectra):
           # check for maximum length
           length = len(spec.mz) if len(spec.mz) <= max_num_peaks else max_num_peaks


           # assign the values to the array
           mz[i, 0:length] = np.array(spec.mz[0:length])
           intensity[i, 0:length] = np.array(spec.intensity[0:length])


           precursor_mass[i] = spec.precursor_mz
           # Mask charge together with polarity, including inference ablations.
           if use_ion_mode:
               precursor_charge[i] = spec.precursor_charge
               ionmode[i] = encode_ionmode(getattr(spec, "ionmode", None))
           if use_adduct:
               adduct[i] = encode_spectrum_adduct(
                   spec,
                   normalize=normalize_adduct_names,
                   unknown_token=adduct_unknown_token,
               )
               if drop_unknown_adducts:
                   adduct_unknown[i] = (
                       spectrum_adduct_status(spec, normalize=normalize_adduct_names)[1]
                       == "unknown"
                   )
           if use_adduct_mass:
               adduct_mass_info[i] = encode_spectrum_adduct_mass(spec)


           if use_ce:
               ce[i] = encode_ce(spec, present_flag=ce_present_flag)


           if use_ion_activation:
               if (spec.ion_activation is None) or (spec.ion_activation == "None"):
                   ia[i] = np.zeros(len(ION_ACTIVATION), dtype=np.int32)
               else:
                   ia[i] = encode_ion_activation(spec.ion_activation)


           if use_ion_method:
               if (spec.ionization_method is None) or (
                   spec.ionization_method == "None"
               ):
                   im[i] = np.zeros(
                       len(IONIZATION_METHODS),
                       dtype=np.int32,
                   )
               else:
                   im[i] = encode_ionization_method(spec.ionization_method)


       # logger.info("Normalizing intensities")
       # Normalize the intensity array
       # intensity = intensity / np.sqrt(np.sum(intensity**2, axis=1, keepdims=True))


       # Adjust ED towards a N classification problem
       ed = float_to_ordinal_class(
           molecule_pairs_input.pair_distances[:, 2].reshape(-1, 1),
           n_classes=n_classes,
       )


       if molecule_pairs.extra_distances is None:
           raise ValueError("extra_distances must be provided for multitask training.")
       mces = molecule_pairs.extra_distances.reshape(-1, 1)


       if use_fingerprints:
           logger.info("Computing molecular fingerprints...")
           fingerprint_0 = np.array(
               [
                   np.array(Tanimoto.compute_fingerprint(s.params["smiles"]))
                   for s in molecule_pairs_input.spectra
               ]
           )
       else:
           fingerprint_0 = np.array([0 for m in molecule_pairs_input.spectra])


       dictionary_data = {
           "index_unique_0": molecule_pairs_input.pair_distances[:, 0].reshape(-1, 1),
           "index_unique_1": molecule_pairs_input.pair_distances[:, 1].reshape(-1, 1),
           "ed": ed,
           "mces": mces,
           # "fingerprint_0": fingerprint_0,
       }


       df_smiles = molecule_pairs_input.df_smiles
       if use_adduct and drop_unknown_adducts and adduct_unknown.any():
           df_smiles = MultitaskDataBuilder._drop_unknown_adduct_spectra(
               df_smiles, adduct_unknown
           )


       return CustomDatasetMultitasking(
           dictionary_data,
           training=training,
           mz=mz,
           intensity=intensity,
           precursor_mass=precursor_mass,
           precursor_charge=precursor_charge,
           df_smiles=df_smiles,
           use_fingerprints=use_fingerprints,
           fingerprint_0=fingerprint_0,
           max_num_peaks=max_num_peaks,
           use_adduct=use_adduct,
           use_ion_mode=use_ion_mode,
           ionmode=ionmode,
           adduct=adduct,
           use_ce=use_ce,
           ce=ce,
           use_ion_activation=use_ion_activation,
           ion_activation=ia,
           use_ion_method=use_ion_method,
           ion_method=im,
           mask_metadata=mask_metadata,
           use_adduct_mass=use_adduct_mass,
           adduct_mass_info=adduct_mass_info,
       )






