from factorypulse.features import rolling_features


def trend_features(df, windows=None, group_cols=None):
    return rolling_features(df, windows=windows or (10, 20, 50), group_cols=group_cols)
