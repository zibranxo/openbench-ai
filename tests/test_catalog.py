"""Unit tests for OpenBench AI dataset catalog, filtering, and statistics (v0.2.0)."""

from __future__ import annotations

from pathlib import Path

import pytest

from openbench.catalog import DatasetCatalog
from openbench.dataset import DatasetLoader
from openbench.exceptions import EmptyDatasetError


def test_catalog_discovers_all_ten_builtin_categories() -> None:
    """DatasetCatalog discovers twelve dataset files across the ten built-in categories (227 examples)."""
    repo_root = Path(__file__).resolve().parent.parent
    catalog = DatasetCatalog(repo_root / "datasets")
    entries = catalog.list_datasets()

    assert len(entries) == 12
    total_records = sum(e.total_records for e in entries)
    assert total_records == 227

    discovered_categories = {cat for e in entries for cat in e.categories}
    expected_categories = {
        "reasoning",
        "mathematics",
        "coding",
        "debugging",
        "instruction_following",
        "factual_knowledge",
        "safety",
        "multilingual",
        "summarization",
        "structured_output",
    }
    assert discovered_categories == expected_categories


def test_catalog_filtering_by_category_and_difficulty() -> None:
    """DatasetCatalog and Dataset.filter accurately filter by category, difficulty, tag, and language."""
    repo_root = Path(__file__).resolve().parent.parent
    catalog = DatasetCatalog(repo_root / "datasets")

    math_entries = catalog.list_datasets(category="mathematics")
    assert len(math_entries) == 2
    assert {e.total_records for e in math_entries} == {20, 15}
    assert sum(e.total_records for e in math_entries) == 35

    multilingual_ds = DatasetLoader.load(
        repo_root / "datasets" / "multilingual" / "sample.jsonl",
        languages=["es"],
    )
    assert len(multilingual_ds) >= 2
    assert all(r.language == "es" for r in multilingual_ds.records)

    with pytest.raises(EmptyDatasetError):
        multilingual_ds.filter(languages=["nonexistent_lang_code"])


def test_catalog_inspect_and_compute_stats() -> None:
    """DatasetCatalog.inspect_dataset and compute_stats return checksums, lengths, and provenance."""
    repo_root = Path(__file__).resolve().parent.parent
    factual_path = repo_root / "datasets" / "factual_knowledge" / "sample.jsonl"

    inspection = DatasetCatalog.inspect_dataset(factual_path, sample_limit=2)
    assert inspection["total_records"] == 20
    assert len(inspection["sample_records"]) == 2
    assert len(inspection["checksum"]) == 64

    stats = DatasetCatalog.compute_stats(repo_root / "datasets")
    assert stats["files_count"] == 12
    assert stats["total_records"] == 227
    assert stats["records_with_structured_validation"] == 20
    assert stats["records_with_rationale"] >= 8
    assert stats["prompt_char_length"]["min"] > 0


def test_catalog_uses_bundled_datasets_from_empty_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DatasetCatalog() and DatasetLoader.load('datasets/...') work from an empty directory."""
    monkeypatch.chdir(tmp_path)
    entries = DatasetCatalog().list_datasets()
    assert len(entries) >= 12
    assert any("reasoning" in e.categories for e in entries)

    ds = DatasetLoader.load("datasets/reasoning/sample.jsonl")
    assert len(ds) == 20


def test_catalog_explicit_root_and_cwd_datasets_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit datasets_root wins over CWD datasets/, which wins over bundled datasets."""
    import json
    from importlib import resources as importlib_resources

    import openbench.catalog as catalog_mod

    # Simulate an installed wheel package directory via importlib.resources.
    pkg_dir = tmp_path / "site_pkg" / "openbench"
    bundled = pkg_dir / "datasets" / "reasoning"
    bundled.mkdir(parents=True)
    (bundled / "sample.jsonl").write_text(
        json.dumps({"id": "pkg_1", "category": "reasoning", "prompt": "p?", "expected_answer": "a"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(importlib_resources, "files", lambda _pkg: pkg_dir)
    monkeypatch.setattr(catalog_mod.resources, "files", lambda _pkg: pkg_dir)

    work = tmp_path / "empty_cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    entries_pkg = DatasetCatalog().list_datasets()
    assert [e.total_records for e in entries_pkg] == [1]
    assert entries_pkg[0].relative_path.replace("\\", "/") == "datasets/reasoning/sample.jsonl"

    # A local datasets/ directory in CWD overrides the bundled copy.
    local_dir = work / "datasets" / "custom"
    local_dir.mkdir(parents=True)
    (local_dir / "local.jsonl").write_text(
        json.dumps({"id": "loc_1", "category": "custom", "prompt": "p?", "expected_answer": "a"}) + "\n",
        encoding="utf-8",
    )
    entries_cwd = DatasetCatalog().list_datasets()
    assert [list(e.categories) for e in entries_cwd] == [["custom"]]

    # An explicit datasets_root wins over both CWD and bundled copies.
    explicit = tmp_path / "explicit_ds"
    explicit.mkdir()
    (explicit / "exp.jsonl").write_text(
        json.dumps({"id": "exp_1", "category": "expcat", "prompt": "p?", "expected_answer": "a"}) + "\n",
        encoding="utf-8",
    )
    entries_exp = DatasetCatalog(explicit).list_datasets()
    assert [list(e.categories) for e in entries_exp] == [["expcat"]]

