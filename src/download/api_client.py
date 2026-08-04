
from src.download.loader_config import LoaderConfig
from src.config.logger import logger
import requests

class BillingAPIClient:
    """Thin HTTP client for the billing endpoint."""

    def __init__(self, config: LoaderConfig) -> None:
        self.config = config
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {config.bearer_token}",
                "Content-Type": "application/json",
            }
        )

    def fetch(self) -> list[dict]:
        """POST the NIT to the endpoint and return the decoded JSON records."""
        logger.info("Requesting billing data for NIT %s", self.config.nit)
        response = self.session.post(
            self.config.endpoint_url,
            json={"nit": self.config.nit},
            timeout=self.config.timeout,
        )
        response.raise_for_status()

        records = response.json()
        if not isinstance(records, list):
            raise TypeError(f"Expected a list of records, got {type(records).__name__}.")

        logger.info("Received %d records (status %d)", len(records), response.status_code)
        return records

    def close(self) -> None:
        self.session.close()