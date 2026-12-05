"""Bundle the Python modules used by the repository's historical experiment runners."""

import io
import tarfile


def experiment_sources(project):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as tar:
        for package in (
            "examples",
            "lulouchi",
            "lulouchi/core",
            "lulouchi/prepare",
            "lulouchi/monitoring",
        ):
            for file in sorted((project / package).glob("*.py")):
                tar.add(file, arcname=str(file.relative_to(project)))
    return output.getvalue()
