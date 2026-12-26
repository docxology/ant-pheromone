# Versioning and releases

ant-pheromone uses calendar versioning (`YYYY.MM.DD`). The current declared version is `2026.12.24`, matching the newest recorded change date in `CHANGELOG.md`. The metadata adoption does not create a tag or change any recorded model result.

Version `2026.12.24` must agree across:

1. `pyproject.toml` → `[project].version = "2026.12.24"` (metadata-only PEP 621 manifest with no build backend; the single root module is directly importable)
2. `CITATION.cff` → `version: "2026.12.24"` with MIT license and repository code
3. `CHANGELOG.md` → newest released heading `## [2026.12.24] - 2026-12-24`, with `## [Unreleased]` kept
4. `docs/manuscript/config.yaml` → `paper.version: "2026.12.24"`

Check consistency with:

```bash
python scripts/check_versioning.py
```

There is no `src/<package>/__init__.py` because the repository deliberately keeps a single root module; the standard checker reports this as an expected recommended warning documented in `compliance_profile.yaml`.

Before release: keep code, docs, manuscript, figure outputs, tests, and `CHANGELOG.md` in sync; add release notes under `docs/releases/`; record validation evidence; and tag only with maintainer authorization. Never move or delete tags or minted DOIs, and never hand-edit generated figures or rendered outputs without regenerating them from their producer.
