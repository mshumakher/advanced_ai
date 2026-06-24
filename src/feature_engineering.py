import numpy as np
import pandas as pd


class FeatureEngineer:
    """Create simple biomechanical features that are easy to explain."""

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        safe_radius = result["pelvic_radius"].replace(0, np.nan)
        result["pelvic_incidence_to_radius"] = (result["pelvic_incidence"] / safe_radius).fillna(0)
        result["lordosis_minus_tilt"] = result["lumbar_lordosis_angle"] - result["pelvic_tilt"]
        result["slope_radius_interaction"] = result["sacral_slope"] * result["pelvic_radius"]
        return result

