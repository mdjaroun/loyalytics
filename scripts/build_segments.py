"""Write reports/segments.json and reports/top_segments.csv from the real dataset."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn import config, data, segments  # noqa: E402


def main() -> None:
    df = segments.add_bands(data.load_clean())
    out = {"n_customers": len(df), "overall_churn_rate": float(df[config.TARGET].mean()), "features": {}}
    for col in segments.categorical_features(df) + ["TenureBand", "ChargeBand"]:
        out["features"][col] = segments.churn_by_feature(df, col).to_dict("records")
    out["revenue"] = segments.revenue_at_risk(df)
    top = segments.top_segments(df)
    out["top_segments"] = top.to_dict("records")
    (config.REPORTS_DIR / "segments.json").write_text(json.dumps(out, indent=1, default=float))
    top.to_csv(config.REPORTS_DIR / "top_segments.csv", index=False)
    print(top.to_string())
    print(out["revenue"])


if __name__ == "__main__":
    main()
