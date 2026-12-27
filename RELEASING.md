# Releasing PyTopo3D

PyTopo3D publishes to [PyPI](https://pypi.org/project/pytopo3d/) automatically when a GitHub Release is published — see `.github/workflows/publish.yml` (PyPI Trusted Publishing via OIDC, no stored token).

## When to release

Cut a release only when one of these holds; otherwise let changes accumulate on `main`:

- **Milestone** — a planned milestone has landed and the changelog records its scope.
- **Urgent user-facing fix** — install-broken, a crash, data loss, or a security issue.

**Merge ≠ release.** Merge PRs as soon as they are ready, but do not cut a release per PR. Batch related changes — especially fixes in the *same subsystem* — into one release. (For example, the `0.2.0` STL axis-convention fix and the `0.2.1` STL-resolution fix touched the same subsystem and ideally would have shipped together as one release.)

## Versioning (SemVer)

`MAJOR.MINOR.PATCH`. While the project is in `0.x`:

- **PATCH** (`0.2.0 → 0.2.1`) — backwards-compatible bug fixes.
- **MINOR** (`0.1.x → 0.2.0`) — new features, **or a breaking change** (permitted in `0.x`).
- A release number should map to a meaningful unit of change. Assign the next available number for the scope of the change.

## Checklist for every release

- [ ] Bump `version` in `pyproject.toml` (PyPI rejects re-uploading an existing version).
- [ ] Add a `CHANGELOG.md` section; put **breaking changes** at the top with a migration note.
- [ ] Check the README, notebook install cells, migration notes and changelog against the version to publish. Verify the README links and images on main.
- [ ] For a silently-changed behaviour, emit a one-time transition warning for one release and remove it the next (see the `0.2.0` STL axis-convention change for the pattern).
- [ ] CI (the CPU test matrix) is green on `main`.
- [ ] For a risky breaking change, consider shipping a release candidate (e.g. `0.3.0rc1`) first.

## How to publish

1. Make sure `pyproject.toml` `version` and `CHANGELOG.md` are updated and merged to `main`. The pull request that changes the version also builds the sdist and the wheel, installs each of them and solves with it. If something else was merged since, start *Publish to PyPI* from the Actions tab to repeat this on `main`. That uploads nothing.
2. Create a GitHub Release whose tag is `vX.Y.Z`, targeting `main`. Publishing the release triggers `publish.yml`, which builds and tries the two files again, compares their version with the tag and uploads them via Trusted Publishing. With a required reviewer on the environment `pypi`, the upload waits for an approval in the Actions tab.
3. Verify the new version is live at <https://pypi.org/simple/pytopo3d/>. **Do not** trust the JSON API at `/pypi/pytopo3d/json` for this — it is heavily cached and can lag for minutes.

If the build or a check fails, PyPI has received nothing, but Zenodo has already archived the release. Run the job again if the files are not the cause. Otherwise fix the cause on `main` and release under the next number.

## Reproducibility

- **Never yank old versions.** PyTopo3D is used in research; `pip install pytopo3d==<old>` must keep working so past results remain reproducible.

> Publishing is irreversible: a PyPI version can never be re-uploaded or fully deleted.
