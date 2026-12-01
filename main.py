import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from dataset.dataset_generic import Generic_MIL_Dataset
from utils.core_utils import train


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split_dir", required=True)
    parser.add_argument("--label_map", required=True)
    parser.add_argument("--results_dir", default="./results")
    parser.add_argument("--start_fold", type=int, default=0)
    parser.add_argument("--end_fold", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--in_dim", type=int, default=768)
    parser.add_argument("--slide_in_dim", type=int, default=512)
    parser.add_argument("--clinical_out_dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--activation", choices=("relu", "gelu"), default="relu")
    return parser.parse_args()


def main(args):
    label_map = json.loads(args.label_map)
    if not isinstance(label_map, dict) or not label_map:
        raise ValueError("--label_map must be a non-empty JSON object.")

    label_map = {str(key): int(value) for key, value in label_map.items()}
    args.n_classes = len(set(label_map.values()))
    os.makedirs(args.results_dir, exist_ok=True)

    dataset = Generic_MIL_Dataset(
        csv_path=args.csv_path,
        data_dir=args.data_dir,
        label_dict=label_map,
        seed=args.seed,
        feature_dim=args.in_dim,
        slide_dim=args.slide_in_dim,
    )

    available_folds = sorted(
        int(name.split("_")[1].split(".")[0])
        for name in os.listdir(args.split_dir)
        if name.startswith("splits_") and name.endswith(".csv")
    )
    if not available_folds:
        raise FileNotFoundError("No splits_*.csv files were found in split_dir.")

    start = args.start_fold
    end = args.end_fold
    folds = [fold for fold in available_folds if fold >= start]
    if end is not None:
        folds = [fold for fold in folds if fold < end]

    if not folds:
        raise ValueError("No folds remain after applying start_fold and end_fold.")

    records = []
    for fold in folds:
        split_path = os.path.join(args.split_dir, f"splits_{fold}.csv")
        train_dataset, val_dataset = dataset.return_splits(split_path)
        result, _, _ = train((train_dataset, val_dataset), fold, args)
        records.append(result)

    summary = pd.DataFrame(records)
    summary.to_csv(os.path.join(args.results_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False))
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")


if __name__ == "__main__":
    main(parse_args())

