import numpy as np
import torch
import scipy.io as sio


def convert_ndarray_to_tensor(complex_ndarray):
    real_tensor = torch.view_as_real(torch.tensor(complex_ndarray, dtype=torch.cfloat))
    return real_tensor


def load_test_set(test_path):
    test_dict = sio.loadmat(test_path)
    test_set, test_label_set, R_set = [test_dict['test_set'], test_dict['test_label_set'], test_dict['R_set']]
    test_set = convert_ndarray_to_tensor(test_set)
    test_label_set = convert_ndarray_to_tensor(test_label_set)
    return test_set, test_label_set, R_set
