"""
The dumped partial datasets are checked if they are identical for fixed seeds.
The datasets are dumped when save_data option is set True in the mh.prepare_data function.
"""

import copy
import glob
import logging
import os
import unittest

import numpy as np

from flarestack.analyses.agn_cores.shared_agncores import agn_subset_catalogue
from flarestack.analyses.tde.shared_TDE import tde_catalogue_name
from flarestack.core.minimisation import MinimisationHandler
from flarestack.data.public import icecube_ps_3_year

dataset = icecube_ps_3_year.get_seasons("IC86-2012")
catalogue1 = tde_catalogue_name("jetted")
catalogue2 = agn_subset_catalogue("radioloud", "radioselected", 100)


class TestIdenticalDataset(unittest.TestCase):
    def setUp(self):
        pass

    def test_identical_dataset(self):
        logging.info("Testing identical BG dataset with the same seed.")

        # llh_dict / inj_dict do not matter here
        llh_dict = {
            "llh_name": "std_matrix_kde_enabled",
            "llh_sig_time_pdf": {
                "time_pdf_name": "steady",
            },
            "llh_bkg_time_pdf": {
                "time_pdf_name": "steady",
            },
            "llh_energy_pdf": {"energy_pdf_name": "power_law"},
            "llh_spatial_pdf": {"spatial_pdf_name": "northern_tracks_king"},
        }
        inj_dict = {
            "injection_sig_time_pdf": {"time_pdf_name": "steady"},
            "injection_bkg_time_pdf": {"time_pdf_name": "steady"},
            "injection_energy_pdf": {"energy_pdf_name": "power_law", "gamma": 2.0},
        }

        # prepare two MH instances for different catalogues
        mh_dict1 = {
            "name": "tests/test_identical_dataset1",
            "mh_name": "fixed_weights",
            "inj_name": "scrambled_data_injector",
            "dataset": dataset,
            "catalogue": catalogue1,
            "llh_dict": llh_dict,
            "inj_dict": inj_dict,
            "scale": 5.0,
            "n_steps": 1,
            "n_trials": 1,
        }
        mh1 = MinimisationHandler.create(mh_dict1)

        mh_dict2 = copy.deepcopy(mh_dict1)
        mh_dict2["name"] = "tests/test_identical_dataset2"
        mh_dict2["catalogue"] = catalogue2
        mh2 = MinimisationHandler.create(mh_dict2)

        logging.info("Creating 2 MH instances complete.")

        # prepare BG datasets for multiple trials
        N_trials = 10
        for n_trial in range(N_trials):
            _ = mh1.prepare_dataset(scale=0.0, seed=n_trial, save_data=True)
            _ = mh2.prepare_dataset(scale=0.0, seed=n_trial, save_data=True)

        # define dataset directories for the two MH instances
        fs_scratch_dir = os.environ["FLARESTACK_SCRATCH_DIR"]
        fs_scratch_dir = os.path.join(fs_scratch_dir, "flarestack__data/")

        dataset_base_dir1 = os.path.join(
            fs_scratch_dir, "storage/datasets", mh_dict1["name"]
        )
        dataset_base_dir2 = os.path.join(
            fs_scratch_dir, "storage/datasets", mh_dict2["name"]
        )

        logging.info(
            "File count for partial dataset (MH1): %s",
            len(glob.glob(os.path.join(dataset_base_dir1, f"0/dataset_*.npy"))),
        )
        logging.info(
            "File count for partial dataset (MH2): %s",
            len(glob.glob(os.path.join(dataset_base_dir2, f"0/dataset_*.npy"))),
        )

        # compare partial datasets dumped for each trial
        columns_to_check = (
            np.load(
                os.path.join(dataset_base_dir1, "0/dataset_0.npy"), allow_pickle=True
            )
            .item()["IC86-2012"]
            .keys()
        )
        for n_trial in range(N_trials):

            ref_data = None
            for n_case, dataset_dir in enumerate(
                [dataset_base_dir1, dataset_base_dir2]
            ):
                file = os.path.join(dataset_dir, f"0/dataset_{n_trial}.npy")
                data = np.load(file, allow_pickle=True).item()["IC86-2012"]

                if n_case == 0:
                    ref_data = data.copy()
                else:
                    for col in columns_to_check:
                        self.assertEqual(ref_data[col].tolist(), data[col].tolist())


if __name__ == "__main__":
    unittest.main()
