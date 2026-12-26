from factorypulse.shadow import ShadowComparison, compare_predictions


class ShadowDeployment:
    def compare(self, machine_id: str, production: dict, staging: dict, tolerance: float = 0.1):
        return compare_predictions(production, staging, machine_id, tolerance)


__all__ = ["ShadowComparison", "ShadowDeployment", "compare_predictions"]
