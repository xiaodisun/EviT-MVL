from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset


DATA_PATH = Path(__file__).resolve().parent / "data" / "handwritten.mat"


class Handwritten(Dataset):
    """Six feature views of the same 2,000 handwritten digits."""

    def __init__(self):
        data = loadmat(DATA_PATH)
        self.views = [
            MinMaxScaler().fit_transform(view).astype(np.float32)
            for view in data["X"][0]
        ]
        classes, self.labels = np.unique(data["Y"].ravel(), return_inverse=True)
        self.num_classes = len(classes)
        self.view_dims = [view.shape[1] for view in self.views]

    def __getitem__(self, index):
        return [view[index] for view in self.views], self.labels[index]

    def __len__(self):
        return len(self.labels)

    def perturb_test_views(self, test_indices, rng):
        """Add Gaussian noise and replace one view for conflicting samples."""
        donor_by_class = {
            label: [view[np.flatnonzero(self.labels == label)[0]].copy()
                    for view in self.views]
            for label in range(self.num_classes)
        }

        noisy_indices = rng.choice(
            test_indices, size=int(0.10 * len(test_indices)), replace=False
        )
        for index in noisy_indices:
            view_ids = rng.choice(
                len(self.views),
                size=rng.integers(1, len(self.views)),
                replace=False,
            )
            for view_id in view_ids:
                view = self.views[view_id]
                view[index] = rng.normal(view[index], 0.5)

        conflict_indices = rng.choice(
            test_indices, size=int(0.40 * len(test_indices)), replace=False
        )
        for index in conflict_indices:
            view_id = rng.integers(len(self.views))
            other_class = (self.labels[index] + 1) % self.num_classes
            self.views[view_id][index] = donor_by_class[other_class][view_id]
