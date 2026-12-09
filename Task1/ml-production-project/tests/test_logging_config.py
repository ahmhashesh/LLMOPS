import logging
import os
import subprocess
import sys

from production_app.config import PROJECT_ROOT


def test_configure_logging_applies_environment_level_with_existing_handler() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import logging; "
                "root = logging.getLogger(); "
                "root.setLevel(logging.INFO); "
                "root.addHandler(logging.StreamHandler()); "
                "from production_app.logging_config import configure_logging; "
                "configure_logging(); "
                "print(root.level)"
            ),
        ],
        cwd=PROJECT_ROOT,
        env={**os.environ, "LOG_LEVEL": "DEBUG"},
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == str(logging.DEBUG)
