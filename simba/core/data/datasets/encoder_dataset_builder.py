import copy


import numpy as np


from simba.core.data.datasets.encoder_dataset import CustomDatasetEncoder
from simba.core.data.preprocessor import Preprocessor
from simba.core.data.encoding import (
   IONIZATION_METHODS,
   ION_ACTIVATION,
   ADDUCT_MASS_FEATURES,
   adduct_vocab_size,
   ce_width,
   encode_ce,
   encode_spectrum_adduct,
   encode_spectrum_adduct_mass,
   encode_ionmode,
   encode_ionization_method,
   encode_ion_activation,
)




def prepare_encoder_dataset(
   spectra,
   max_num_peaks=100,
   normalize_adduct_names=False,
   adduct_unknown_token=False,
   ce_present_flag=False,
):
   """
   Preprocess spectra and create encoder dataset.


   Args:
       spectra: Input spectra to preprocess
       max_num_peaks: Maximum number of peaks to keep per spectrum
       normalize_adduct_names: Map alternative adduct spellings onto the vocabulary
       adduct_unknown_token: Extra one-hot slot for adducts outside the vocabulary
           (must match the model's model.features.adduct_unknown_token)
       ce_present_flag: Add a CE-known column (must match the model's
           model.features.ce_present_flag)


   Returns:
       CustomDatasetEncoder ready for training/inference
   """
   # Preprocess the data
   pp = Preprocessor()
   spectra = [copy.deepcopy(s) for s in spectra]
   spectra = pp.preprocess_all_spectra(spectra, max_num_peaks=max_num_peaks)


   # Get the mz, intensity values and precursor data
   mz = np.zeros((len(spectra), max_num_peaks), dtype=np.float32)
   intensity = np.zeros((len(spectra), max_num_peaks), dtype=np.float32)
   precursor_mass = np.zeros((len(spectra), 1), dtype=np.float32)
   precursor_charge = np.zeros((len(spectra), 1), dtype=np.int32)
  
   # Metadata fields (initialized with default values)
   ionmode = np.zeros((len(spectra), 1), dtype=np.float32)
   adduct = np.zeros(
       (len(spectra), adduct_vocab_size(adduct_unknown_token)), dtype=np.float32
   )
   adduct_mass_info = np.zeros(
       (len(spectra), len(ADDUCT_MASS_FEATURES)), dtype=np.float32
   )
   ce = np.zeros((len(spectra), ce_width(ce_present_flag)), dtype=np.float32)
   ia = np.zeros((len(spectra), len(ION_ACTIVATION)), dtype=np.int32)
   im = np.zeros((len(spectra), len(IONIZATION_METHODS)), dtype=np.int32)


   for i, spectrum in enumerate(spectra):
       # check for maximum length
       length = (
           len(spectrum.mz) if len(spectrum.mz) <= max_num_peaks else max_num_peaks
       )


       # assign the values to the array
       mz[i, 0:length] = np.array(spectrum.mz[0:length])
       intensity[i, 0:length] = np.array(spectrum.intensity[0:length])


       precursor_mass[i] = spectrum.precursor_mz
       precursor_charge[i] = spectrum.precursor_charge
      
       # Extract metadata if available
       # Ion mode and adduct use the same encoding as the pair dataset.
       ionmode[i] = encode_ionmode(getattr(spectrum, "ionmode", None))
       adduct[i] = encode_spectrum_adduct(
           spectrum,
           normalize=normalize_adduct_names,
           unknown_token=adduct_unknown_token,
       )
       # Only read by the model when model.features.use_adduct_mass is on.
       adduct_mass_info[i] = encode_spectrum_adduct_mass(spectrum)


       # Collision Energy
       ce[i] = encode_ce(spectrum, present_flag=ce_present_flag)
      
       # Ion Activation
       if hasattr(spectrum, 'ion_activation') and spectrum.ion_activation is not None and spectrum.ion_activation != "None":
           ia[i] = encode_ion_activation(spectrum.ion_activation)
       else:
           ia[i] = np.zeros(len(ION_ACTIVATION), dtype=np.int32)
      
       # Ionization Method
       if hasattr(spectrum, 'ionization_method') and spectrum.ionization_method is not None and spectrum.ionization_method != "None":
           im[i] = encode_ionization_method(spectrum.ionization_method)
       else:
           im[i] = np.zeros(len(IONIZATION_METHODS), dtype=np.int32)


   # Normalize the intensity array
   intensity = intensity / np.sqrt(np.sum(intensity**2, axis=1, keepdims=True))


   spectrum_data = {
       "mz": mz,
       "intensity": intensity,
       "precursor_mass": precursor_mass,
       "precursor_charge": precursor_charge,
       "ionmode": ionmode,
       "adduct": adduct,
       "adduct_mass_info": adduct_mass_info,
       "ce": ce,
       "ion_activation": ia,
       "ion_method": im,
   }


   return CustomDatasetEncoder(spectrum_data)






