"""Packaging parity verifier and deterministic manifest/checksum generator.

Verifies that every consumer deliverable (canonical files, loose copies,
submission folders, and ``.zip`` archive members) is byte-identical via SHA-256
and writes ``MANIFEST.csv`` and ``CHECKSUMS.sha256`` as the final step.
"""

from __future__ import annotations

import csv
import hashlib
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from meddraft_ai.core.safe_ops import TriStateVerdict


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 check: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ParityFinding:
    code: str
    artifact: str
    target: str
    message: str
    expected_sha256: str = ""
    actual_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PackagingParityReport:
    verdict: TriStateVerdict = "VACUOUS"
    checked_copies: int = 0
    canonical_hashes: dict[str, str] = field(default_factory=dict)
    findings: list[ParityFinding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "checked_copies": self.checked_copies,
            "canonical_hashes": dict(self.canonical_hashes),
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Packaging Parity Report: {self.verdict}",
            "",
            f"- Canonical artifacts: {len(self.canonical_hashes)}",
            f"- Consumer copies verified: {self.checked_copies}",
            f"- Findings: {len(self.findings)}",
            "",
        ]
        for f in self.findings:
            lines.append(f"- **[{f.code}] {f.artifact} in {f.target}**: {f.message}")
        return "\n".join(lines).strip() + "\n"


def _match_zip_member(names: Sequence[str], artifact_key: str) -> Optional[str]:
    norm_key = artifact_key.replace("\\", "/").lstrip("./")
    if norm_key in names:
        return norm_key
    suffix_matches = [n for n in names if n.replace("\\", "/").endswith("/" + norm_key)]
    if suffix_matches:
        return sorted(suffix_matches)[0]
    basename = Path(norm_key).name
    base_matches = [n for n in names if Path(n).name == basename]
    if base_matches:
        return sorted(base_matches)[0]
    return None


def verify_packaging_parity(
    canonical_files: Mapping[str, Path | str],
    *,
    consumer_dirs: Sequence[Path | str] = (),
    zip_archives: Sequence[Path | str] = (),
) -> PackagingParityReport:
    """Verify byte-for-byte SHA-256 parity across canonical files, loose folders, and zips."""
    report = PackagingParityReport()
    if not canonical_files or (not consumer_dirs and not zip_archives):
        report.verdict = "VACUOUS"
        return report

    for rel_name, path_like in canonical_files.items():
        p = Path(path_like)
        if not p.is_file():
            report.findings.append(
                ParityFinding(
                    code="CANONICAL_MISSING",
                    artifact=rel_name,
                    target=str(p),
                    message=f"Canonical deliverable missing on disk: {p}",
                )
            )
            continue
        report.canonical_hashes[rel_name] = sha256_file(p)

    # Check loose consumer directories
    for cdir in consumer_dirs:
        dpath = Path(cdir)
        for rel_name, expected_sha in report.canonical_hashes.items():
            report.checked_copies += 1
            cand = dpath / rel_name
            if not cand.is_file():
                cand_base = dpath / Path(rel_name).name
                cand = cand_base if cand_base.is_file() else cand
            if not cand.is_file():
                report.findings.append(
                    ParityFinding(
                        code="CONSUMER_COPY_MISSING",
                        artifact=rel_name,
                        target=str(dpath),
                        expected_sha256=expected_sha,
                        message=f"Missing consumer copy '{rel_name}' inside '{dpath}'.",
                    )
                )
                continue
            actual_sha = sha256_file(cand)
            if actual_sha != expected_sha:
                report.findings.append(
                    ParityFinding(
                        code="HASH_MISMATCH",
                        artifact=rel_name,
                        target=str(cand),
                        expected_sha256=expected_sha,
                        actual_sha256=actual_sha,
                        message=f"Stale/divergent copy '{cand}': sha256={actual_sha} != canonical={expected_sha}.",
                    )
                )

    # Check .zip archive copies
    for zpath_like in zip_archives:
        zpath = Path(zpath_like)
        if not zpath.is_file():
            for rel_name, expected_sha in report.canonical_hashes.items():
                report.checked_copies += 1
                report.findings.append(
                    ParityFinding(
                        code="ZIP_ARCHIVE_MISSING",
                        artifact=rel_name,
                        target=str(zpath),
                        expected_sha256=expected_sha,
                        message=f"Consumer zip archive missing: {zpath}",
                    )
                )
            continue
        with zipfile.ZipFile(zpath, "r") as zf:
            members = [info.filename for info in zf.infolist() if not info.is_dir()]
            for rel_name, expected_sha in report.canonical_hashes.items():
                report.checked_copies += 1
                member = _match_zip_member(members, rel_name)
                if member is None:
                    report.findings.append(
                        ParityFinding(
                            code="ZIP_MEMBER_MISSING",
                            artifact=rel_name,
                            target=str(zpath),
                            expected_sha256=expected_sha,
                            message=f"Deliverable '{rel_name}' missing from archive '{zpath.name}'.",
                        )
                    )
                    continue
                actual_sha = sha256_bytes(zf.read(member))
                if actual_sha != expected_sha:
                    report.findings.append(
                        ParityFinding(
                            code="HASH_MISMATCH",
                            artifact=rel_name,
                            target=f"{zpath.name}:{member}",
                            expected_sha256=expected_sha,
                            actual_sha256=actual_sha,
                            message=(
                                f"Archive member '{member}' inside '{zpath.name}' "
                                f"has sha256={actual_sha} != canonical={expected_sha}."
                            ),
                        )
                    )

    if report.findings:
        report.verdict = "FAIL"
    elif report.checked_copies == 0:
        report.verdict = "VACUOUS"
    else:
        report.verdict = "PASS"
    return report


def generate_manifest_and_checksums(
    target_dir: Path | str,
    *,
    manifest_name: str = "MANIFEST.csv",
    checksums_name: str = "CHECKSUMS.sha256",
    exclude_names: Iterable[str] = (),
) -> tuple[Path, Path]:
    """Generate deterministic ``MANIFEST.csv`` and ``CHECKSUMS.sha256`` as the final step."""
    root = Path(target_dir)
    root.mkdir(parents=True, exist_ok=True)
    skip = {manifest_name, checksums_name, *{str(x) for x in exclude_names}}

    rows: list[dict[str, Any]] = []
    checksum_lines: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel in skip or p.name in skip:
            continue
        digest = sha256_file(p)
        size = p.stat().st_size
        rows.append({"relative_path": rel, "size_bytes": size, "sha256": digest})
        checksum_lines.append(f"{digest}  {rel}")

    manifest_path = root / manifest_name
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["relative_path", "size_bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)

    checksums_path = root / checksums_name
    checksums_path.write_text("\n".join(checksum_lines) + ("\n" if checksum_lines else ""), encoding="utf-8")
    return manifest_path, checksums_path
