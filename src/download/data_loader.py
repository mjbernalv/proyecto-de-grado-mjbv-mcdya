"""
Module for downloading invoice-line-level billing data from the API and storing it as a dated CSV.

Usage:
    python -m src.download.load_data
    python -m src.download.load_data --nit 800031524 --data-dir /tmp/data
"""
from src.download.api_client import BillingAPIClient
from src.download.loader_config import LoaderConfig
from src.config.logger import logger
from src.config import env
from datetime import date
from pathlib import Path
import pandas as pd
import argparse


class BillingDataLoader:
    """Fetch the billing data, flatten it and persist it as a dated CSV."""

    FILENAME_TEMPLATE = "df_{run_date:%Y-%m-%d}.csv"

    def __init__(self, config: LoaderConfig, client: BillingAPIClient | None = None) -> None:
        self.config = config
        self.client = client or BillingAPIClient(config)

    @staticmethod
    def to_dataframe(records: list[dict]) -> pd.DataFrame:
        """Normalize the nested JSON response into a flat DataFrame."""
        df = pd.json_normalize(records)
        logger.info("Normalized DataFrame: %d rows x %d columns", len(df), df.shape[1])
        return df

    def output_path(self, run_date: date | None = None) -> Path:
        run_date = run_date or date.today()
        return self.config.data_dir / self.FILENAME_TEMPLATE.format(run_date=run_date)

    def save(self, df: pd.DataFrame, run_date: date | None = None) -> Path:
        """Write the DataFrame to `data/df_YYYY-MM-DD.csv` and return the path."""
        path = self.output_path(run_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info("Saved %d rows to %s", len(df), path)
        return path

    def run(self, run_date: date | None = None) -> Path:
        """Full pipeline: fetch -> normalize -> save."""
        try:
            records = self.client.fetch()
        finally:
            self.client.close()

        df = self.to_dataframe(records)
        if df.empty:
            raise ValueError("The API returned no records; nothing was saved.")

        return self.save(df, run_date)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nit", help="Client tax ID to query (defaults to NIT in .env).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        help=f"Directory for the output CSV (defaults to {env.RAW_DATA_DIR}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)

    config = LoaderConfig.from_env(nit = args.nit, data_dir = args.data_dir)
    return BillingDataLoader(config).run()

if __name__ == "__main__":
    main()