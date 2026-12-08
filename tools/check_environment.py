"""Check the installed tracking runtime without creating a job or downloading assets."""

import importlib
import importlib.metadata
import json
from pathlib import Path


def check(action, *args):
    try:
        return {"status": "ok", "detail": action(*args)}
    except Exception as exc:
        return {"status": "error", "detail": str(exc)[:350] or type(exc).__name__}


def package_version(module, package):
    library = importlib.import_module(module)
    if module == "cv2":
        import numpy as np

        ok, png = library.imencode(".png", np.zeros((8, 8), np.uint8))
        if not ok or library.imdecode(png, library.IMREAD_GRAYSCALE).shape != (8, 8):
            raise ValueError("PNG round trip failed")
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return library.__version__


def dependencies():
    requirements = Path(__file__).with_name("requirements.txt").read_text().splitlines()
    pins = dict(line.split("==", 1) for line in requirements if "==" in line)
    checks = {}
    for key, module, package in (
        ("numpy", "numpy", "numpy"),
        ("opencv", "cv2", "opencv-python-headless"),
    ):
        result = check(package_version, module, package)
        if result["status"] == "ok" and result["detail"] != pins[package]:
            result.update(status="warning", expected=pins[package])
        checks[key] = result
    return checks


def load_models():
    from pelvis_solver import load_model

    # Branches of the anatomical solver used for the workbench's pelvis output.
    variants = (
        "detail", "parts-model", "heading-model", "inclination-model",
        "head-locate", "head-face", "person-detector", "human-landmarks",
    )
    for name in variants:
        try:
            if load_model(name).empty():
                raise ValueError("empty ONNX model")
        except Exception as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return str(len(variants))


def import_scripts(*modules):
    for module in modules:
        importlib.import_module(module)
    return ""


def main():
    checks = dependencies()
    skipped = {"status": "skipped"}
    core = all(row["status"] != "error" for row in checks.values())
    checks["solver"] = (
        check(import_scripts, "ground_solver", "verify_trajectory") if core else skipped
    )
    checks["models"] = (
        check(load_models) if checks["solver"]["status"] == "ok" else skipped
    )
    checks["decoder"] = check(import_scripts, "decode_video") if core else skipped
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
