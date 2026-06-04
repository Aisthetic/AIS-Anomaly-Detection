from __future__ import annotations

import numpy as np
import pandas as pd


def split_by_mmsi(
    frame: pd.DataFrame,
    train_fraction: float = 0.8,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    unique_mmsi = np.array(sorted(int(value) for value in frame["MMSI"].dropna().unique()))
    if unique_mmsi.size == 0:
        raise ValueError("Cannot split an empty trajectory dataset.")

    shuffled = unique_mmsi.copy()
    rng = np.random.default_rng(random_seed)
    rng.shuffle(shuffled)

    if shuffled.size == 1:
        train_size = 1
    else:
        train_size = int(np.floor(shuffled.size * train_fraction))
        train_size = min(max(train_size, 1), shuffled.size - 1)

    train_mmsi = set(int(value) for value in shuffled[:train_size])
    split_df = pd.DataFrame(
        {
            "MMSI": shuffled.astype(int),
            "split": ["train" if int(value) in train_mmsi else "test" for value in shuffled],
        }
    ).sort_values("MMSI", kind="stable")

    train_df = frame.loc[frame["MMSI"].isin(train_mmsi)].copy().reset_index(drop=True)
    test_df = frame.loc[~frame["MMSI"].isin(train_mmsi)].copy().reset_index(drop=True)
    return train_df, test_df, split_df


def split_by_mmsi_train_val_test(
    frame: pd.DataFrame,
    train_fraction: float = 0.8,
    validation_fraction_of_train: float = 0.1,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_full_df, test_df, train_test_split_df = split_by_mmsi(
        frame=frame,
        train_fraction=train_fraction,
        random_seed=random_seed,
    )
    train_mmsi = train_test_split_df.loc[train_test_split_df["split"].eq("train"), "MMSI"].astype(int).to_numpy()
    if train_mmsi.size == 0:
        raise ValueError("Train/validation split requires at least one training MMSI.")

    shuffled = train_mmsi.copy()
    rng = np.random.default_rng(random_seed + 1)
    rng.shuffle(shuffled)

    if shuffled.size == 1:
        val_size = 0
    else:
        val_size = int(np.floor(shuffled.size * validation_fraction_of_train))
        val_size = min(max(val_size, 1), shuffled.size - 1)

    val_mmsi = set(int(value) for value in shuffled[:val_size])
    train_mmsi_final = set(int(value) for value in shuffled[val_size:])

    split_rows = []
    for value in sorted(int(mmsi) for mmsi in frame["MMSI"].dropna().unique()):
        if value in val_mmsi:
            split = "val"
        elif value in train_mmsi_final:
            split = "train"
        else:
            split = "test"
        split_rows.append({"MMSI": value, "split": split})
    split_df = pd.DataFrame(split_rows)

    train_df = frame.loc[frame["MMSI"].isin(train_mmsi_final)].copy().reset_index(drop=True)
    val_df = frame.loc[frame["MMSI"].isin(val_mmsi)].copy().reset_index(drop=True)
    test_df = frame.loc[~frame["MMSI"].isin(train_mmsi_final | val_mmsi)].copy().reset_index(drop=True)
    return train_df, val_df, test_df, split_df
