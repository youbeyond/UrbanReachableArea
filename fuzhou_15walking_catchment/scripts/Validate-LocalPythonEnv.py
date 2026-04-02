from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
JUPYTER_ROOT = PROJECT_ROOT / ".jupyter"
REPORT_PATH = PROJECT_ROOT / "work" / "local_python_env_validation_report.json"
BOUNDARY_SHP = Path(r"F:\GlobalReachableArea\urban_boundary\urban_boundary_merge.shp")


def build_env() -> dict[str, str]:
    cache_root = PROJECT_ROOT / ".cache"
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_CACHE_DIR"] = str(cache_root / "pip")
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_INPUT"] = "1"
    env["TMP"] = str(cache_root / "tmp")
    env["TEMP"] = env["TMP"]
    env["MPLCONFIGDIR"] = str(cache_root / "matplotlib")
    env["JUPYTER_CONFIG_DIR"] = str(JUPYTER_ROOT / "config")
    env["JUPYTER_DATA_DIR"] = str(JUPYTER_ROOT / "data")
    env["JUPYTER_PATH"] = str(JUPYTER_ROOT / "share" / "jupyter")
    env["IPYTHONDIR"] = str(JUPYTER_ROOT / "ipython")
    return env


def run_python_snippet(name: str, code: str, timeout: int = 30) -> dict[str, object]:
    command = [str(VENV_PYTHON), "-c", code]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=build_env(),
            check=True,
        )
        return {
            "name": name,
            "ok": True,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "name": name,
            "ok": False,
            "stdout": (exc.stdout or "").strip(),
            "stderr": (exc.stderr or "").strip(),
            "error": f"Timed out after {timeout} seconds",
        }
    except subprocess.CalledProcessError as exc:
        return {
            "name": name,
            "ok": False,
            "stdout": exc.stdout.strip(),
            "stderr": exc.stderr.strip(),
            "error": f"Exited with code {exc.returncode}",
        }


def validate() -> dict[str, object]:
    if not VENV_PYTHON.exists():
        raise SystemExit(f"Missing venv python: {VENV_PYTHON}")

    checks: list[dict[str, object]] = []

    modules = [
        ("numpy", "import json, time; t=time.perf_counter(); import numpy; print(json.dumps({'module':'numpy','seconds':round(time.perf_counter()-t,3),'version':numpy.__version__}))"),
        ("matplotlib", "import json, time; t=time.perf_counter(); import matplotlib; print(json.dumps({'module':'matplotlib','seconds':round(time.perf_counter()-t,3),'version':matplotlib.__version__}))"),
        ("rasterio", "import json, time; t=time.perf_counter(); import rasterio; print(json.dumps({'module':'rasterio','seconds':round(time.perf_counter()-t,3),'version':rasterio.__version__}))"),
        ("geopandas", "import json, time; t=time.perf_counter(); import geopandas; print(json.dumps({'module':'geopandas','seconds':round(time.perf_counter()-t,3),'version':geopandas.__version__}))"),
        ("sklearn", "import json, time; t=time.perf_counter(); import sklearn; print(json.dumps({'module':'sklearn','seconds':round(time.perf_counter()-t,3),'version':sklearn.__version__}))"),
        ("numba", "import json, time; t=time.perf_counter(); import numba; print(json.dumps({'module':'numba','seconds':round(time.perf_counter()-t,3),'version':numba.__version__}))"),
    ]

    for module_name, snippet in modules:
        checks.append(run_python_snippet(f"import_{module_name}", snippet))

    checks.append(
        run_python_snippet(
            "rasterio_open_inputs",
            "\n".join(
                [
                    "import json",
                    "import rasterio",
                    f"paths = {[str(PROJECT_ROOT / 'inputs' / 'city_23.tif'), str(PROJECT_ROOT / 'inputs' / 'worldpop_city_23.tif')]!r}",
                    "meta = []",
                    "for path in paths:",
                    "    with rasterio.open(path) as src:",
                    "        meta.append({'path': path, 'shape': [src.height, src.width], 'count': src.count})",
                    "print(json.dumps(meta))",
                ]
            ),
        )
    )
    checks.append(
        run_python_snippet(
            "geopandas_read_boundary",
            (
                "import json, geopandas; "
                f"gdf=geopandas.read_file(r'{BOUNDARY_SHP}'); "
                "print(json.dumps({'rows': int(len(gdf)), 'columns': list(gdf.columns[:10])}))"
            ),
        )
    )
    checks.append(
        run_python_snippet(
            "numpy_load_npz",
            "\n".join(
                [
                    "import json",
                    "import numpy as np",
                    f"paths = {[str(PROJECT_ROOT / 'checkpoints' / 'city_23_fullpoint_profile_features.npz'), str(PROJECT_ROOT / 'checkpoints' / 'city_23_fullpoint_radial_features.npz')]!r}",
                    "summary = []",
                    "for path in paths:",
                    "    with np.load(path) as data:",
                    "        summary.append({'path': path, 'keys': list(data.files)[:10]})",
                    "print(json.dumps(summary))",
                ]
            ),
        )
    )
    checks.append(
        run_python_snippet(
            "numba_njit",
            "\n".join(
                [
                    "import json",
                    "from numba import njit",
                    "@njit",
                    "def add_one(value):",
                    "    return value + 1",
                    "print(json.dumps({'result': int(add_one(41))}))",
                ]
            ),
        )
    )

    try:
        result = subprocess.run(
            [str(VENV_PYTHON), "-m", "jupyter", "kernelspec", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
            env=build_env(),
            check=True,
        )
        checks.append(
            {
                "name": "jupyter_kernelspec_list",
                "ok": True,
                "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip(),
            }
        )
    except subprocess.TimeoutExpired as exc:
        checks.append(
            {
                "name": "jupyter_kernelspec_list",
                "ok": False,
                "stdout": (exc.stdout or "").strip(),
                "stderr": (exc.stderr or "").strip(),
                "error": "Timed out after 30 seconds",
            }
        )
    except subprocess.CalledProcessError as exc:
        checks.append(
            {
                "name": "jupyter_kernelspec_list",
                "ok": False,
                "stdout": exc.stdout.strip(),
                "stderr": exc.stderr.strip(),
                "error": f"Exited with code {exc.returncode}",
            }
        )

    return {
        "project_root": str(PROJECT_ROOT),
        "venv_python": str(VENV_PYTHON),
        "all_passed": all(check["ok"] for check in checks),
        "checks": checks,
    }


def main() -> int:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = validate()
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
