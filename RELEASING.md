# Releasing PyTopo3D

PyTopo3D publishes to [PyPI](https://pypi.org/project/pytopo3d/) when a GitHub Release is published and the upload is approved — see `.github/workflows/publish.yml` (PyPI Trusted Publishing via OIDC, no stored token).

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
- [ ] If GPU code or its CPU reference changed, `pytest tests/gpu` passes on a real CUDA GPU at the commit to release.
- [ ] *Publish to PyPI* is green on the pull request with the new version, including the tests on Apple silicon. Do not create the GitHub Release before that. A fault found later costs a version number.
- [ ] For a risky breaking change, consider shipping a release candidate (e.g. `0.3.0rc1`) first.

## How to publish

1. Make sure `pyproject.toml` `version` and `CHANGELOG.md` are updated and merged to `main`. The pull request that changes the version also builds the sdist and the wheel, installs each of them, solves with it and runs the tests on Apple silicon. If something else was merged since, start *Publish to PyPI* from the Actions tab to repeat this on `main`. That uploads nothing.
2. Create a GitHub Release whose tag is `vX.Y.Z`, or `vX.Y.Zrc1` for a release candidate, targeting `main`. Publishing the release triggers `publish.yml`, which builds the two files again, compares the tag with their version and its commit with `main`, repeats the checks and uploads the files via Trusted Publishing. The upload needs every check to pass, also the one on Apple silicon, and then an approval in the Actions tab. Approve it only if the run shows these checks. A tag on an older commit runs the workflow of that commit, which may have no checks.
3. Verify that the sdist and the wheel of the new version are both live at <https://pypi.org/simple/pytopo3d/>. **Do not** trust the JSON API at `/pypi/pytopo3d/json` for this — it is heavily cached and can lag for minutes.

### If a release fails

Before the upload, PyPI has received nothing. Zenodo archives the release all the same.

- **No free Mac, or a network problem.** Choose *Re-run failed jobs*, if need be several times. GitHub often has no Mac and then cancels the job on Apple silicon after 15 minutes without a step. That says nothing about the code.
- **A wrong tag or commit, while the version is right.** A new run keeps both and fails again. Delete the release and its tag, then publish it again with the right ones.
- **Anything else.** Fix it on `main` and release under the next number. A new run would use the old commit again.

If the upload itself fails, PyPI may already have one of the two files. Choose *Re-run failed jobs*, which sends the same files again. *Re-run all jobs* builds different files, and PyPI refuses those under a name that it already has.

## Reproducibility

- **Never yank old versions.** PyTopo3D is used in research; `pip install pytopo3d==<old>` must keep working so past results remain reproducible.

> Publishing is irreversible: a PyPI version can never be re-uploaded or fully deleted.
