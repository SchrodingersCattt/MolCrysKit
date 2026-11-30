# Runtime Recovery

Read only after `mck` is missing or a documented command reports a
version/capability error.

Install or upgrade to at least the current cited MolCrysKit release. Use a
lower bound, not an exact pin, so a working newer install is not downgraded.
Keep the bound in sync with the package version cited in `CITATION.cff`:

```bash
python -m pip install --upgrade "molcrys-kit[desktop]>=0.9.1"
mck --version
```

If you are already working from a MolCrysKit source checkout, install that
checkout with `python -m pip install ".[desktop]"` instead of replacing it
with a PyPI pin.

Use the same interpreter for installation and execution. Do not reinstall,
upgrade unrelated dependencies, inspect package internals, or probe unrelated
commands. After installation, retry the original command once. If it still
fails, preserve the exact error and stop changing the environment.
