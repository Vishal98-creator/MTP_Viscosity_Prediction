from sklearn.model_selection import GroupShuffleSplit

def compoundwise_train_test_split(df, group_col="Compound_ID", test_size=0.20, random_state=42):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    train_groups = set(train_df[group_col].dropna())
    test_groups = set(test_df[group_col].dropna())
    assert train_groups.isdisjoint(test_groups), "Compound leakage detected."

    return train_df, test_df
