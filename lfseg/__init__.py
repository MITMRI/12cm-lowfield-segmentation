"""Low-field segmentation: data management and evaluation shared by the brain and hand work."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class LfsegError(RuntimeError):
    """A rule was broken (missing config, unregistered dataset, test-set misuse...). Message says what to fix."""
