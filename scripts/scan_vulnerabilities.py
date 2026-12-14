"""Scan dependency vulnerabilities and generate SBOM reports."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
from pathlib import Path
import sys
import tomllib
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

OSV_ENDPOINT = "https://api.osv.dev/v1/querybatch"
PYPI_REGISTRY = "https://pypi.org/simple"
MAX_RESPONSE_BYTES = 4 * 1024 * 1024


def generate_sbom(
    lockfile_path: Path = Path("uv.lock"),
    output_path: Path = Path("reports/security/sbom.json"),
) -> dict[str, Any]:
    """Generate CycloneDX-format SBOM from locked dependency graph."""
    if not lockfile_path.is_file():
        raise FileNotFoundError(f"Lockfile not found at {lockfile_path}")

    with open(lockfile_path, "rb") as f:
        lock_data = tomllib.load(f)

    packages = lock_data.get("package", [])
    components = []
    for pkg in packages:
        source = pkg.get("source", {})
        if pkg.get("name") == "feedback-chart-generation" and source in (
            {"virtual": "."},
            {"editable": "."},
        ):
            continue
        components.append(
            {
                "type": "library",
                "name": pkg.get("name"),
                "version": pkg.get("version"),
                "purl": f"pkg:pypi/{quote(str(pkg.get('name')), safe='')}@{quote(str(pkg.get('version')), safe='')}",
                "properties": [
                    {
                        "name": "feedback:registry",
                        "value": pkg.get("source", {}).get("registry", "unsupported"),
                    }
                ],
            }
        )

    sbom: dict[str, Any] = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "properties": [
                {
                    "name": "feedback:lockfile-sha256-lf",
                    "value": hashlib.sha256(
                        lockfile_path.read_bytes().replace(b"\r\n", b"\n")
                    ).hexdigest(),
                }
            ],
            "component": {
                "name": "feedback-chart-generation",
                "type": "application",
                "version": "0.1.0",
            },
        },
        "components": components,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(sbom, f, indent=2)

    logger.info(f"Generated SBOM with {len(components)} components at {output_path}")
    return sbom


def _post_osv(queries: list[dict[str, Any]]) -> dict[str, Any]:
    request = Request(
        OSV_ENDPOINT,
        data=json.dumps({"queries": queries}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=20) as response:
        payload = response.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES:
        raise ValueError("OSV response exceeds 4 MiB")
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("OSV response must be an object")
    return data


def query_osv_packages(packages: list[dict[str, str]]) -> list[list[str]]:
    """Query actual OSV advisories, retaining per-package pagination and coverage."""
    findings: list[set[str]] = [set() for _ in packages]
    for offset in range(0, len(packages), 100):
        pending = [
            (
                index,
                {
                    "package": {"name": package["name"], "ecosystem": "PyPI"},
                    "version": package["version"],
                },
            )
            for index, package in enumerate(packages[offset : offset + 100], offset)
        ]
        seen_tokens: dict[int, set[str]] = {}
        for _ in range(20):
            response = _post_osv([query for _, query in pending])
            results = response.get("results")
            if not isinstance(results, list) or len(results) != len(pending):
                raise ValueError(
                    "OSV response coverage does not match requested packages"
                )
            next_page = []
            for (index, query), result in zip(pending, results):
                if not isinstance(result, dict) or set(result) - {
                    "vulns",
                    "next_page_token",
                }:
                    raise ValueError("OSV returned an invalid package result")
                vulnerabilities = result.get("vulns", [])
                if not isinstance(vulnerabilities, list):
                    raise ValueError("OSV vulnerabilities must be an array")
                for vulnerability in vulnerabilities:
                    identifier = (
                        vulnerability.get("id")
                        if isinstance(vulnerability, dict)
                        else None
                    )
                    if not isinstance(identifier, str) or not identifier:
                        raise ValueError("OSV vulnerability is missing its advisory ID")
                    findings[index].add(identifier)
                token = result.get("next_page_token", "")
                if not isinstance(token, str):
                    raise ValueError("OSV pagination token must be a string")
                if token:
                    tokens = seen_tokens.setdefault(index, set())
                    if token in tokens:
                        raise ValueError("OSV repeated a pagination token")
                    tokens.add(token)
                    next_page.append((index, {**query, "page_token": token}))
            if not next_page:
                break
            pending = next_page
        else:
            raise ValueError("OSV pagination exceeded the 20-page safety limit")
    return [sorted(ids) for ids in findings]


def check_vulnerabilities(
    exceptions_path: Path | None = None,
    sbom_path: Path = Path("reports/security/sbom.json"),
    strict: bool = False,
    report_path: Path | None = None,
) -> bool:
    """Fail on advisory findings, incomplete coverage or scanner errors in every mode.

    The legacy strict argument remains accepted, but normal mode also fails
    closed. Unsigned exception files cannot bypass the scan. Only explicitly
    identified PyPI registry components are covered by this scanner.
    """
    report_path = report_path or sbom_path.with_name("vulnerability_scan.json")
    if report_path.resolve() == sbom_path.resolve():
        logger.error("Scan report must not overwrite the input SBOM")
        return False
    report: dict[str, Any] = {
        "schema_version": 1,
        "scanner": "OSV querybatch",
        "endpoint": OSV_ENDPOINT,
        "policy": "all_advisories_block",
        "scanned_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sbom_sha256": None,
        "sbom_sha256_normalization": "lf",
        "status": "SCAN_ERROR",
        "queried_components": 0,
        "total_components": 0,
        "unsupported_components": [],
        "findings": [],
        "errors": [],
    }
    try:
        if not sbom_path.is_file():
            generate_sbom(output_path=sbom_path)
        raw = sbom_path.read_bytes()
        report["sbom_sha256"] = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        sbom = json.loads(raw)
        components = sbom.get("components") if isinstance(sbom, dict) else None
        if not isinstance(components, list) or not components:
            raise ValueError("SBOM must contain a nonempty components array")
        report["total_components"] = len(components)
        packages = []
        for component in components:
            if not isinstance(component, dict):
                raise ValueError("Invalid SBOM component")
            name, version = component.get("name"), component.get("version")
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(version, str)
                or not version
            ):
                raise ValueError(
                    "Every SBOM component needs a package name and version"
                )
            properties = component.get("properties", [])
            registry = (
                [
                    item.get("value")
                    for item in properties
                    if isinstance(item, dict)
                    and item.get("name") == "feedback:registry"
                ]
                if isinstance(properties, list)
                else []
            )
            package = {"name": name, "version": version}
            expected_purl = f"pkg:pypi/{quote(name, safe='')}@{quote(version, safe='')}"
            if registry != [PYPI_REGISTRY] or component.get("purl") != expected_purl:
                report["unsupported_components"].append(package)
            else:
                packages.append(package)
        advisories = query_osv_packages(packages)
        report["queried_components"] = len(packages)
        report["findings"] = [
            {**package, "advisory_ids": ids}
            for package, ids in zip(packages, advisories)
            if ids
        ]
        if exceptions_path is not None:
            report["errors"].append(
                "Exception signature/approval verification is unavailable; exception files cannot authorize suppression."
            )
        report["status"] = (
            "NO_GO"
            if report["findings"]
            or report["unsupported_components"]
            or report["errors"]
            else "CLEAN"
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Advisory scan %s: %s/%s components queried, %s affected entries, %s unsupported; report %s",
        report["status"],
        report["queried_components"],
        report["total_components"],
        len(report["findings"]),
        len(report["unsupported_components"]),
        report_path,
    )
    return report["status"] == "CLEAN"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan vulnerabilities and generate SBOM."
    )
    parser.add_argument("--sbom-only", action="store_true", help="Only generate SBOM")
    parser.add_argument(
        "--exceptions",
        type=Path,
        default=None,
        help="Exception file (suppression unavailable; scan will fail closed)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Accepted for compatibility; every scan fails closed",
    )
    parser.add_argument("--lockfile", type=Path, default=Path("uv.lock"))
    parser.add_argument(
        "--sbom-output", type=Path, default=Path("reports/security/sbom.json")
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("reports/security/vulnerability_scan.json"),
    )
    args = parser.parse_args()

    generate_sbom(args.lockfile, args.sbom_output)
    if not args.sbom_only:
        success = check_vulnerabilities(
            exceptions_path=args.exceptions,
            sbom_path=args.sbom_output,
            strict=args.strict,
            report_path=args.report_output,
        )
        if not success:
            sys.exit(1)


if __name__ == "__main__":
    main()
