"""One-shot: copy an AcqStore TIF tree to a mixed OIR/TIF destination tree.

Read-only source stays untouched. For each ``*.tif`` under ``SRC_ROOT``, look up
the same relative path with a ``.oir`` extension in ``OIR_CANDIDATE_ROOTS``
(ordered; first hit wins).

- Matched: copy the OIR into the mirrored dst path; copy AcqStore sidecars with
  ``.tif`` renamed to ``.oir`` in the filename; optionally rewrite
  ``{stem}.tif`` → ``{stem}.oir`` inside those sidecar contents. Do **not**
  copy the Olympus ``{stem}.txt`` header for matched rows.
- Unmatched: copy the original ``.tif``, ``{stem}.txt``, and all
  ``{stem}.tif.*`` sidecars as-is (no rename, no content rewrite).

Refuse to write if ``DST_ROOT`` already exists. No CLI arguments — edit the
hard-coded paths and phase flags below, then run from the acqstore repo root::

    uv run python scripts/convert_kymflow/swap_tif_with_oir.py
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

# --- PATHS ---
SRC_ROOT = Path(
    "/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-v3"
)
DST_ROOT = Path(
    "/Users/cudmore/data/declan-manuscript-2026/data/stall-analysis/declan-stall-oir-v4"
)
# Ordered: first relative-path hit wins.
OIR_CANDIDATE_ROOTS: list[Path] = [
    Path("/Users/cudmore/data/declan-manuscript-2026/data/found_oir_files"),
    Path(
        "/Users/cudmore/Sites/cs_project/cloudscope-data/tmp/"
        "declan-data/manuscript_velocity_202606"
    ),
]
# ---------------------

# --- PHASES / FLAGS ---
# True: print the full plan only (no mkdir, no copy).
# False: write DST_ROOT (refuses if it already exists).
DRY_RUN = False

# When writing matched text sidecars, replace "{stem}.tif" with "{stem}.oir".
# (No-op for trees whose sidecars do not embed the image filename.)
REWRITE_MATCHED_SIDECAR_CONTENTS = True
# ---------------------

_SKIP_NAMES = {".DS_Store"}


@dataclass(frozen=True)
class AcqPlan:
    """Planned actions for one source ``*.tif`` acquisition."""

    rel_tif: str
    stem: str
    parent_rel: str
    action: str  # "oir_swap" | "tif_passthrough"
    oir_src: Path | None
    oir_candidate_root: Path | None


def _index_oir_candidates(
    candidate_roots: list[Path],
) -> tuple[dict[str, tuple[Path, Path]], list[str]]:
    """Build relative-oir-path → (absolute path, root) using first-hit-wins.

    Args:
        candidate_roots: Ordered candidate roots to search.

    Returns:
        Mapping of relative ``.oir`` path to ``(oir_path, root)``, plus warning
        lines (missing roots; summarized later-root overlaps).
    """
    index: dict[str, tuple[Path, Path]] = {}
    warnings: list[str] = []
    skipped_by_root: dict[Path, int] = {}
    for root in candidate_roots:
        if not root.is_dir():
            warnings.append(f"candidate root missing (skipped): {root}")
            continue
        for oir in sorted(root.rglob("*.oir")):
            rel = oir.relative_to(root).as_posix()
            if rel in index:
                skipped_by_root[root] = skipped_by_root.get(root, 0) + 1
                continue
            index[rel] = (oir, root)
    for root, n_skip in skipped_by_root.items():
        warnings.append(
            f"{n_skip} relative oir path(s) already claimed by an earlier "
            f"candidate root; skipped under {root}"
        )
    return index, warnings


def _build_plans(
    src_root: Path,
    oir_index: dict[str, tuple[Path, Path]],
) -> list[AcqPlan]:
    """Plan OIR swap vs TIF passthrough for every source TIF.

    Args:
        src_root: Read-only AcqStore source root.
        oir_index: Relative ``.oir`` path → ``(path, candidate_root)``.

    Returns:
        One plan per source ``*.tif``, sorted by relative path.
    """
    plans: list[AcqPlan] = []
    for tif in sorted(src_root.rglob("*.tif")):
        rel_tif = tif.relative_to(src_root).as_posix()
        if not rel_tif.endswith(".tif"):
            continue
        rel_oir = rel_tif[: -len(".tif")] + ".oir"
        parent_rel = str(Path(rel_tif).parent.as_posix())
        if parent_rel == ".":
            parent_rel = ""
        stem = Path(rel_tif).stem
        hit = oir_index.get(rel_oir)
        if hit is None:
            plans.append(
                AcqPlan(
                    rel_tif=rel_tif,
                    stem=stem,
                    parent_rel=parent_rel,
                    action="tif_passthrough",
                    oir_src=None,
                    oir_candidate_root=None,
                )
            )
        else:
            oir_src, cand_root = hit
            plans.append(
                AcqPlan(
                    rel_tif=rel_tif,
                    stem=stem,
                    parent_rel=parent_rel,
                    action="oir_swap",
                    oir_src=oir_src,
                    oir_candidate_root=cand_root,
                )
            )
    return plans


def _sidecar_files(src_root: Path, plan: AcqPlan) -> list[Path]:
    """Return ``{stem}.tif.*`` sidecar paths next to the source TIF.

    Args:
        src_root: Read-only source root.
        plan: Acquisition plan.

    Returns:
        Sorted list of sidecar files (json/csv/etc.), excluding the ``.tif``.
    """
    parent = src_root / plan.parent_rel if plan.parent_rel else src_root
    prefix = f"{plan.stem}.tif."
    return sorted(
        p
        for p in parent.iterdir()
        if p.is_file() and p.name.startswith(prefix) and p.name not in _SKIP_NAMES
    )


def _txt_path(src_root: Path, plan: AcqPlan) -> Path | None:
    """Return ``{stem}.txt`` beside the TIF if it exists.

    Args:
        src_root: Read-only source root.
        plan: Acquisition plan.

    Returns:
        Path to the Olympus header txt, or None if absent.
    """
    parent = src_root / plan.parent_rel if plan.parent_rel else src_root
    txt = parent / f"{plan.stem}.txt"
    return txt if txt.is_file() else None


def _dst_sidecar_name(src_name: str, stem: str, *, matched: bool) -> str:
    """Map a source sidecar filename to the destination filename.

    Args:
        src_name: Source sidecar basename (starts with ``{stem}.tif.``).
        stem: Image stem without extension.
        matched: True when this acquisition is an OIR swap.

    Returns:
        Destination basename.
    """
    if not matched:
        return src_name
    prefix = f"{stem}.tif."
    if not src_name.startswith(prefix):
        raise ValueError(f"unexpected sidecar name {src_name!r} for stem {stem!r}")
    return f"{stem}.oir." + src_name[len(prefix) :]


def _rewrite_sidecar_text(text: str, stem: str) -> str:
    """Replace ``{stem}.tif`` with ``{stem}.oir`` in sidecar text.

    Args:
        text: Original sidecar contents.
        stem: Image stem without extension.

    Returns:
        Possibly rewritten text.
    """
    return text.replace(f"{stem}.tif", f"{stem}.oir")


def _copy_file(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst``, creating parent directories as needed.

    Args:
        src: Source file.
        dst: Destination file.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _write_text(dst: Path, text: str, src_for_stat: Path) -> None:
    """Write text to ``dst`` and copy timestamps from ``src_for_stat``.

    Args:
        dst: Destination file.
        text: File contents.
        src_for_stat: Source file whose mtime/atime are preserved.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
    shutil.copystat(src_for_stat, dst)


def _print_plan_summary(plans: list[AcqPlan], warnings: list[str]) -> None:
    """Print match summary and per-acquisition actions.

    Args:
        plans: Built acquisition plans.
        warnings: Index/build warnings to surface.
    """
    n_swap = sum(1 for p in plans if p.action == "oir_swap")
    n_pass = sum(1 for p in plans if p.action == "tif_passthrough")
    print(f"SRC_ROOT={SRC_ROOT}")
    print(f"DST_ROOT={DST_ROOT}")
    print(f"DRY_RUN={DRY_RUN}")
    print(f"REWRITE_MATCHED_SIDECAR_CONTENTS={REWRITE_MATCHED_SIDECAR_CONTENTS}")
    print("OIR_CANDIDATE_ROOTS (first hit wins):")
    for root in OIR_CANDIDATE_ROOTS:
        print(f"  - {root}")
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"acquisitions: {len(plans)}  oir_swap={n_swap}  tif_passthrough={n_pass}")
    print("--- plan ---")
    for plan in plans:
        if plan.action == "oir_swap":
            print(
                f"OIR_SWAP  {plan.rel_tif}  <-  {plan.oir_src}  "
                f"(root={plan.oir_candidate_root})"
            )
        else:
            print(f"TIF_PASS  {plan.rel_tif}")


def _execute(plans: list[AcqPlan], src_root: Path, dst_root: Path) -> None:
    """Write the destination tree according to ``plans``.

    Args:
        plans: Acquisition plans.
        src_root: Read-only source root.
        dst_root: Destination root (must not already exist).

    Raises:
        FileExistsError: If ``dst_root`` already exists.
        FileNotFoundError: If ``src_root`` is missing.
    """
    if not src_root.is_dir():
        raise FileNotFoundError(f"SRC_ROOT does not exist: {src_root}")
    if dst_root.exists():
        raise FileExistsError(
            f"DST_ROOT already exists (refuse to merge/overwrite): {dst_root}"
        )

    dst_root.mkdir(parents=True, exist_ok=False)

    n_files = 0
    for plan in plans:
        parent_dst = dst_root / plan.parent_rel if plan.parent_rel else dst_root
        parent_dst.mkdir(parents=True, exist_ok=True)
        src_tif = src_root / plan.rel_tif

        if plan.action == "oir_swap":
            assert plan.oir_src is not None
            dst_oir = parent_dst / f"{plan.stem}.oir"
            _copy_file(plan.oir_src, dst_oir)
            n_files += 1
            for sc in _sidecar_files(src_root, plan):
                dst_name = _dst_sidecar_name(sc.name, plan.stem, matched=True)
                dst_sc = parent_dst / dst_name
                if REWRITE_MATCHED_SIDECAR_CONTENTS and _is_text_sidecar(sc):
                    text = sc.read_text(encoding="utf-8", errors="replace")
                    new_text = _rewrite_sidecar_text(text, plan.stem)
                    if new_text != text:
                        _write_text(dst_sc, new_text, sc)
                    else:
                        _copy_file(sc, dst_sc)
                else:
                    _copy_file(sc, dst_sc)
                n_files += 1
            # Matched: deliberately do not copy {stem}.txt
        else:
            _copy_file(src_tif, parent_dst / src_tif.name)
            n_files += 1
            txt = _txt_path(src_root, plan)
            if txt is not None:
                _copy_file(txt, parent_dst / txt.name)
                n_files += 1
            for sc in _sidecar_files(src_root, plan):
                _copy_file(sc, parent_dst / sc.name)
                n_files += 1

    print(f"wrote {n_files} file(s) under {dst_root}")


def _is_text_sidecar(path: Path) -> bool:
    """Return True if ``path`` looks like a text AcqStore sidecar.

    Args:
        path: Candidate sidecar path.

    Returns:
        True for ``.json`` / ``.csv`` / ``.txt`` (and dotted variants).
    """
    name = path.name.lower()
    return name.endswith((".json", ".csv", ".txt"))


def main() -> int:
    """Run match planning and optionally write the destination tree.

    Returns:
        Process exit code (0 on success, 1 on configuration/IO errors).
    """
    if not SRC_ROOT.is_dir():
        print(f"ERROR: SRC_ROOT does not exist: {SRC_ROOT}", file=sys.stderr)
        return 1

    oir_index, warnings = _index_oir_candidates(OIR_CANDIDATE_ROOTS)
    plans = _build_plans(SRC_ROOT, oir_index)
    _print_plan_summary(plans, warnings)

    if DRY_RUN:
        print("--- dry run complete (no writes) ---")
        print("Set DRY_RUN = False to write DST_ROOT after deleting it if present.")
        return 0

    try:
        _execute(plans, SRC_ROOT, DST_ROOT)
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Delete DST_ROOT manually, then re-run.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("--- write complete ---")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
