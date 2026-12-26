from factorypulse.drift import detect_drift


def run_drift_check(storage, reference, current, feature_name="value", threshold=0.25):
    result = detect_drift(reference, current, threshold)
    storage.record_drift(
        "ensemble", "1.0.0", feature_name, "psi_ks", result["psi"], threshold, result["is_drift"], result
    )
    return result
