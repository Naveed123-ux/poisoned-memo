"""Download the SAML-D dataset from Kaggle into data/raw/.

Needs a Kaggle API token (see https://www.kaggle.com/settings -> API).
The data itself is not stored in this repo (licence: CC BY-NC-SA 4.0).
"""
import subprocess
import sys
from pathlib import Path

DATASET = "berkanoztas/synthetic-transaction-monitoring-dataset-aml"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "SAML-D.csv").exists():
        print("SAML-D.csv already downloaded")
        return
    subprocess.run(
        [sys.executable, "-m", "kaggle", "datasets", "download", "-d", DATASET, "-p", str(OUT), "--unzip"],
        check=True,
    )
    print("done:", OUT / "SAML-D.csv")


if __name__ == "__main__":
    main()
