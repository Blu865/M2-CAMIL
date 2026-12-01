import os

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset


LOCATION_MAP = {"胰": 0, "胃": 1, "肠": 2, "肝": 3, "食管": 4}
SEX_MAP = {"女": 0.0, "男": 1.0}


def save_splits(datasets, filename):
    frame = pd.concat(
        [dataset.slide_data["slide_id"] for dataset in datasets],
        axis=1,
        ignore_index=True,
    )
    frame.columns = ["train", "val"]
    frame.to_csv(filename, index=False)


class Generic_MIL_Dataset(Dataset):
    def __init__(
        self,
        csv_path,
        data_dir,
        label_dict,
        seed=1,
        print_info=True,
        feature_dim=768,
        slide_dim=512,
    ):
        self.data_dir = data_dir
        self.feature_dim = feature_dim
        self.slide_dim = slide_dim
        self.label_dict = label_dict
        self.rng = np.random.default_rng(seed)
        self.slide_data = self._read_annotations(csv_path)
        self.age_imputer = SimpleImputer(strategy="mean")
        self.age_scaler = MinMaxScaler()
        self.sex_imputer = SimpleImputer(strategy="most_frequent")
        self._print_info = print_info

    def _read_annotations(self, csv_path):
        data = pd.read_csv(csv_path)
        required = {"slide_id", "label"}
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(f"Missing annotation columns: {sorted(missing)}")

        data["slide_id"] = data["slide_id"].astype(str)
        data["label"] = data["label"].astype(str).map(self.label_dict)
        if data["label"].isna().any():
            raise ValueError("The annotation file contains labels absent from label_dict.")
        data["label"] = data["label"].astype(int)

        if "case_id" not in data:
            data["case_id"] = data["slide_id"]
        data["case_id"] = data["case_id"].astype(str)

        age = pd.to_numeric(
            data["age"] if "age" in data else pd.Series(np.nan, index=data.index),
            errors="coerce",
        )
        sex = data["gender"] if "gender" in data else pd.Series(np.nan, index=data.index)
        if sex.dtype == object:
            sex = sex.map(SEX_MAP)
        data["age_processed"] = age
        data["sex_processed"] = pd.to_numeric(sex, errors="coerce")
        location = (
            data["Location of cancer"]
            if "Location of cancer" in data
            else pd.Series(np.nan, index=data.index)
        )
        data["location_processed"] = location.map(LOCATION_MAP)

        return data.reset_index(drop=True)

    def _make_split(self, split_ids):
        ids = set(split_ids.dropna().astype(str))
        frame = self.slide_data[self.slide_data["slide_id"].isin(ids)].copy()
        frame = frame.reset_index(drop=True)
        return Generic_MIL_Split(
            frame,
            self.data_dir,
            self.feature_dim,
            self.slide_dim,
        )

    def return_splits(self, split_csv):
        split_data = pd.read_csv(split_csv, dtype=str)
        if not {"train", "val"}.issubset(split_data.columns):
            raise ValueError("The split file must contain train and val columns.")

        train_split = self._make_split(split_data["train"])
        val_split = self._make_split(split_data["val"])
        self._fit_clinical_scalers(train_split, val_split)

        if self._print_info:
            print(f"Training samples: {len(train_split)}")
            print(f"Validation samples: {len(val_split)}")

        return train_split, val_split

    def _fit_clinical_scalers(self, train_split, val_split):
        train_age = train_split.slide_data[["age_processed"]]
        train_sex = train_split.slide_data[["sex_processed"]]
        self.age_scaler.fit(self.age_imputer.fit_transform(train_age))
        self.sex_imputer.fit(train_sex)

        for split in (train_split, val_split):
            age = self.age_imputer.transform(split.slide_data[["age_processed"]])
            sex = self.sex_imputer.transform(split.slide_data[["sex_processed"]])
            split.slide_data["age_processed"] = self.age_scaler.transform(age).ravel()
            split.slide_data["sex_processed"] = sex.ravel()

    def __len__(self):
        return len(self.slide_data)

    def __getitem__(self, index):
        raise TypeError("Use the train and validation split datasets.")


class Generic_MIL_Split(Dataset):
    def __init__(self, slide_data, data_dir, feature_dim, slide_dim):
        self.slide_data = slide_data
        self.data_dir = data_dir
        self.feature_dim = feature_dim
        self.slide_dim = slide_dim

    def __len__(self):
        return len(self.slide_data)

    def _load(self, path, shape):
        if os.path.exists(path):
            tensor = torch.load(path, map_location="cpu")
            tensor = tensor.float()
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            return tensor
        return torch.zeros(shape, dtype=torch.float32)

    def _clinical_features(self, row):
        location = row["location_processed"]
        location_vector = np.zeros(5, dtype=np.float32)
        if pd.notna(location):
            location_vector[int(location)] = 1.0
        return torch.tensor(
            [
                float(row["age_processed"]),
                float(row["sex_processed"]),
                *location_vector.tolist(),
            ],
            dtype=torch.float32,
        ).unsqueeze(0)

    def __getitem__(self, index):
        row = self.slide_data.iloc[index]
        slide_id = row["slide_id"]
        he_patch = self._load(
            os.path.join(
                self.data_dir, "HE", "pt_files", "conch_v15", f"{slide_id}.pt"
            ),
            (1, self.feature_dim),
        )
        he_slide = self._load(
            os.path.join(
                self.data_dir, "HE", "pt_files", "titan", f"{slide_id}.pt"
            ),
            (1, self.feature_dim),
        )
        ki67_patch = self._load(
            os.path.join(
                self.data_dir,
                "KI67",
                "pt_files",
                "conch_v15",
                f"{slide_id}-KI67.pt",
            ),
            (he_patch.shape[0], self.feature_dim),
        )
        ki67_slide = self._load(
            os.path.join(
                self.data_dir,
                "KI67",
                "pt_files",
                "madeleine",
                f"{slide_id}-KI67.pt",
            ),
            (1, self.slide_dim),
        )
        clinical = self._clinical_features(row)
        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return (he_patch, he_slide, ki67_patch, ki67_slide, clinical), label


def collate_single(batch):
    if len(batch) != 1:
        raise ValueError("M2CAMIL requires batch_size=1 because slide lengths vary.")
    return batch[0]

