from dataclasses import dataclass
from src.config import env
from pathlib import Path

@dataclass(frozen=True)
class LoaderConfig:
    """Everything the loader needs to run, resolved from the environment."""

    endpoint_url: str
    bearer_token: str
    nit: str
    data_dir: Path = env.RAW_DATA_DIR
    timeout: int = env.REQUEST_TIMEOUT

    @classmethod
    def from_env(cls, nit: str | None = None, data_dir: Path | None = None) -> "LoaderConfig":
        """Build a config from `.env`, with optional overrides (e.g. from the CLI)."""
        values = {
            "ENDPOINT_URL": env.ENDPOINT_URL,
            "BEARER_TOKEN": env.BEARER_TOKEN,
            "NIT": nit or env.NIT,
        }
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise ValueError(
                f"Missing environment variable(s): {', '.join(missing)}. "
                "Set them in the project's .env file."
            )

        return cls(
            endpoint_url=values["ENDPOINT_URL"],
            bearer_token=values["BEARER_TOKEN"],
            nit=values["NIT"],
            data_dir=Path(data_dir) if data_dir else env.RAW_DATA_DIR,
        )