# Runtime Recovery

Read only after `mck` is missing or a documented command reports a
version/capability error.

Check the installed package before changing the environment. Install or
upgrade only if MolCrysKit is missing or older than the current cited
release. Use a lower bound, not an exact pin, so a working newer install
is not downgraded. Keep the bound in sync with the package version cited
in `CITATION.cff`. Do not install or upgrade when the installed version
already meets that bound, and do not upgrade merely because a command
failed for some other reason.

```bash
python -c "import molcrys_kit; print(molcrys_kit.__version__)"
# Only if missing or older than the bound:
python -m pip install "molcrys-kit[desktop]>=0.9.1"
mck --version
```

If you are already working from a MolCrysKit source checkout, install that
checkout with `python -m pip install ".[desktop]"` instead of replacing it
with a PyPI pin.

Use the same interpreter for installation and execution. Do not reinstall,
upgrade unrelated dependencies, inspect package internals, or probe unrelated
commands. After installation, retry the original command once. If it still
fails, preserve the exact error and stop changing the environment.
