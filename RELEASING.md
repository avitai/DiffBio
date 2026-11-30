# Releasing DiffBio

DiffBio publishes through `.github/workflows/publish.yml`.
No commit or tag push creates a release by itself. Release timing and versioning
stay under operator control. The manual `target=github-release` workflow path
creates a GitHub Release for an explicit existing tag with
`softprops/action-gh-release@v2` and `generate_release_notes: true`, then
publishes to PyPI. Publishing an existing GitHub Release also runs the PyPI
upload path.

## Release Checklist

1. Activate the local environment.

   ```bash
   source activate.sh
   ```

2. Bump the package version in `pyproject.toml` (the static `version = "X.Y.Z"`
   field under `[project]`).
3. Update `CHANGELOG.md` by moving unreleased entries under the new version and
   date.
4. Run the release checks.

   ```bash
   uv run pytest
   uv run pre-commit run --all-files
   uv run mkdocs build --strict --clean
   rm -rf dist/
   uv build
   uv run twine check dist/*
   ```

5. Commit the version and changelog updates.
6. Push the release commit and run the macOS workflow on it, and wait for it to pass. No push or
   pull request runs on macOS, so this is the release's macOS check. `--exit-status` makes a
   failed run fail the step (`gh run watch` exits 0 without it).

   ```bash
   git push origin main
   target_sha=$(git rev-parse HEAD)
   gh workflow run macos.yml --ref main
   sleep 15   # the dispatched run takes a few seconds to appear
   run_id=$(gh run list --workflow macos.yml --event workflow_dispatch --branch main \
     --commit "$target_sha" --limit 1 --json databaseId --jq '.[0].databaseId')
   gh run watch "$run_id" --exit-status
   ```

7. Create and push an annotated tag on that commit.

   ```bash
   git tag -a vX.Y.Z -m "diffbio X.Y.Z" "$target_sha"
   git push origin vX.Y.Z
   ```

8. In GitHub Actions, manually run `Publish to PyPI` with:

   - `target=github-release`
   - `version_tag=vX.Y.Z`

   The workflow verifies that the tag exists, creates the GitHub Release with
   generated release notes, then publishes to PyPI.

## Manual Release Recovery

If the manual generated-release workflow is interrupted before creating the
GitHub Release, use GitHub generated notes manually from the exact tagged
commit.

```bash
gh release create vX.Y.Z --target "$target_sha" --generate-notes
```

Publishing that release triggers the same PyPI upload workflow.

## TestPyPI

Use the manual `workflow_dispatch` path in `publish.yml` with `target=testpypi`
when validating publishing setup before a real release.

## PyPI Authentication

The publish workflow uses PyPI trusted publishing (OIDC): the `publish-pypi` and
`publish-testpypi` jobs request an `id-token` and no API token is stored in the
repository. PyPI must trust, for the project `diffbio`:

- Owner: `avitai`
- Repository: `DiffBio`
- Workflow: `publish.yml`
- Environment: `pypi` (and `testpypi` on TestPyPI)

If PyPI rejects the upload with `invalid-publisher`, verify that registration
(<https://pypi.org/manage/account/publishing/>) before looking for secrets; the
expected identity is `repo:avitai/DiffBio:environment:pypi`.
