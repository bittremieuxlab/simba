import copy
import random


import numpy as np




class Augmentation:
   @staticmethod
   def zero_and_pack(arr, zero_idx):
       """
       put zeros to the array and move the nonzero values to the beginning
       """
       mask = np.ones(len(arr), dtype=bool)
       mask[zero_idx] = False
       complement_idx = np.where(mask)[0]


       arr = arr.copy()
       arr[zero_idx] = 0
       nonzero = arr[complement_idx]
       return np.concatenate(
           [nonzero, np.zeros(len(arr) - len(nonzero), dtype=arr.dtype)]
       )


   @staticmethod
   def augment(data_sample, training=False, max_num_peaks=None, mask_metadata=True):
       new_sample = copy.deepcopy(data_sample)
       # new_sample = Augmentation.inversion(new_sample)
       # new_sample = Augmentation.add_noise_to_precursor_mass(new_sample)


       # peak augmentation
       new_sample = Augmentation.normalize_max(new_sample)
       new_sample = Augmentation.peak_augmentation_removal_noise(new_sample)
       new_sample = Augmentation.peak_augmentation_max_peaks(
           new_sample, max_peaks=max_num_peaks
       )


       # precursor mass
       # new_sample = Augmentation.add_false_precursor_masses_negatives(new_sample)
       new_sample = Augmentation.add_false_precursor_masses_positives(new_sample)


       new_sample = Augmentation.random_peak_dropout(new_sample)
       # normalize
       # new_sample = Augmentation.normalize_intensities(new_sample)


       if mask_metadata:
           new_sample = Augmentation.masking_metadata(new_sample)
       return new_sample


   @staticmethod
   def normalize_max(data_sample):
       for sufix in ["_0", "_1"]:
           # put a threshold
           intensity_column = "intensity" + sufix
           mz_column = "mz" + sufix


           # normalization
           intensity = np.array(data_sample[intensity_column])
           mz = data_sample[mz_column]


           intensity = intensity / np.max(intensity, keepdims=True)


           # apply
           data_sample[intensity_column] = intensity
           data_sample[mz_column] = mz


       return data_sample


   @staticmethod
   def peak_augmentation_max_peaks(data_sample, p_augmentation=0.50, max_peaks=100):
       # first normalize to maximum


       ## half of the time select maximum 20, the other half something between 5 and the maximum number of peaks


       if random.random() < p_augmentation:
           if random.random() < 0.5:
               max_augmented_peaks = 20
           else:
               max_augmented_peaks = int(max(20, random.random() * max_peaks))


           for sufix in ["_0", "_1"]:
               # put a threshold
               intensity_column = "intensity" + sufix
               mz_column = "mz" + sufix
               intensity = data_sample[intensity_column]
               mz = data_sample[mz_column]


               # order intensities by amplitude
               intensity_ordered_indexes = np.argsort(intensity)[
                   ::-1
               ]  # flip the order to have the max at the beginning
               indexes_to_be_erased = intensity_ordered_indexes[
                   max_augmented_peaks:-1
               ]


               intensity = Augmentation.zero_and_pack(
                   intensity, indexes_to_be_erased
               )
               mz = Augmentation.zero_and_pack(mz, indexes_to_be_erased)


               # apply
               data_sample[intensity_column] = intensity
               data_sample[mz_column] = mz
           return data_sample
       else:
           return data_sample


   @staticmethod
   def peak_augmentation_removal_noise(
       data_sample, max_percentage=0.01, p_augmentation=0.5
   ):
       if random.random() < p_augmentation:
           # first normalize to maximum
           for sufix in ["_0", "_1"]:
               # put a threshold
               intensity_column = "intensity" + sufix
               mz_column = "mz" + sufix
               intensity = data_sample[intensity_column]
               mz = data_sample[mz_column]


               # remove noise peaks
               max_amplitude = random.random() * max_percentage


               # indexes_to_modify=intensity < max_amplitude
               indexes_to_be_erased = intensity < (
                   max_amplitude * np.max(intensity, keepdims=True)
               )
               intensity = Augmentation.zero_and_pack(
                   intensity, indexes_to_be_erased
               )
               mz = Augmentation.zero_and_pack(mz, indexes_to_be_erased)


               # apply
               data_sample[intensity_column] = intensity
               data_sample[mz_column] = mz
           # put a threshold based on peak amplitude


           return data_sample
       else:
           return data_sample


   @staticmethod
   def normalize_intensities(data_sample, intensity_labels=None):
       if intensity_labels is None:
           intensity_labels = ["intensity_0", "intensity_1"]
       # sqrt root
       for intensity_column in intensity_labels:
           intensity = data_sample[intensity_column]
           intensity = np.sqrt(intensity)
           intensity = intensity / np.sqrt(np.sum(intensity**2, keepdims=True))
           data_sample[intensity_column] = intensity
       return data_sample


   @staticmethod
   def add_false_precursor_masses_positives(
       sample, max_noise=0.01, p_augmentation=0.2
   ):
       """
       create a pair where the precursor masses are very different
       """


       if random.random() < p_augmentation:
           added_noise_factor_0 = random.uniform(-max_noise, max_noise)
           added_noise_factor_1 = random.uniform(-max_noise, max_noise)


           pmz = sample["precursor_mass_0"].copy()
           sample["precursor_mass_0"] = pmz + added_noise_factor_0 * (pmz)
           sample["precursor_mass_1"] = pmz + added_noise_factor_1 * (pmz)
           return sample
       else:
           return sample


   @staticmethod
   def add_false_precursor_masses_negatives(
       sample, max_noise=1.0, p_augmentation=0.10
   ):
       """
       create a pair where the precursor masses are almost the same
       """


       if random.random() < p_augmentation:
           added_noise_factor_0 = random.uniform(-max_noise, max_noise)
           added_noise_factor_1 = random.uniform(-max_noise, max_noise)


           sample["precursor_mass_0"] = (
               sample["precursor_mass_0"]
               + added_noise_factor_0 * (sample["precursor_mass_0"])
           )
           sample["precursor_mass_1"] = (
               sample["precursor_mass_1"]
               + added_noise_factor_1 * (sample["precursor_mass_1"])
           )
           return sample
       else:
           return sample


   @staticmethod
   def random_peak_dropout(data_sample, dropout_rate=0.10, p_augmentation=0.5):
       """
       Randomly zero out a percentage of peaks to simulate partial data loss.
       """
       if random.random() < p_augmentation:
           for suffix in ["_0", "_1"]:
               int_key = "intensity" + suffix
               mz_key = "mz" + suffix
               intensity_array = data_sample[int_key]
               mz_array = data_sample[mz_key]


               n_peaks = len(intensity_array)
               n_drop = int(n_peaks * dropout_rate)
               # choose random peaks to drop
               drop_indices = np.array(random.sample(range(n_peaks), n_drop))
               intensity_array = Augmentation.zero_and_pack(
                   intensity_array, drop_indices
               )
               mz_array = Augmentation.zero_and_pack(mz_array, drop_indices)


               data_sample[int_key] = intensity_array
               data_sample[mz_key] = mz_array
       return data_sample


   @staticmethod
   def masking_metadata(data_sample, p_aug=0.5, p_mask=0.5 * 64 / 63):
       """Mask metadata independently for each spectrum in the pair.


       For each spectrum, p_mask is the probability that masking is applied
       at all; otherwise its metadata is left untouched. The default makes
       P(no metadata masked | augmented) = 0.5, so with the dataset-level
       prob_aug=0.5 a training spectrum keeps all its metadata 75% of the
       time: 0.5 + 0.5 * ((1 - p_mask) + p_mask * 0.5 * 0.5**5) = 0.75.

       When masking is applied, p_aug is the probability of partial masking
       (each metadata group is masked with probability 0.5); otherwise
       all optional metadata groups are masked. Polarity and charge
       are kept together. Precursor mass is not masked. The adduct mass
       features reveal both the adduct and (via the charge used for the
       neutral mass) the polarity, so they are masked whenever either the
       adduct or the polarity group is masked.
       """
       metadata_groups = (
           ("ionmode", "precursor_charge"),
           ("adduct",),
           ("ce",),
           ("ion_activation",),
           ("ion_method",),
       )
       for suffix in ("_0", "_1"):
           if random.random() >= p_mask:
               continue
           mask_all = random.random() >= p_aug
           masked = set()
           for group in metadata_groups:
               if mask_all or random.random() < 0.5:
                   masked.update(group)
                   for field in group:
                       key = field + suffix
                       if key in data_sample:
                           data_sample[key] = 0 * data_sample[key]
           key = "adduct_mass_info" + suffix
           if key in data_sample and ({"adduct", "ionmode"} & masked):
               data_sample[key] = 0 * data_sample[key]
       return data_sample






