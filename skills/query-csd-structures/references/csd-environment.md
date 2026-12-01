# CSD Environment

Read this before querying the Cambridge Structural Database.

## Requirements

- a licensed CSD installation;
- the vendor-provided CCDC Python API;
- access to the intended CSD data version;
- MolCrysKit only if exported structures will be handed to `mck`.

The CCDC API commonly lives in its own conda environment. Activate it using the local CSD installation instructions; do not hard-code a machine-specific activation path in a reusable workflow.

## Verify

```python
import sys
import ccdc
from ccdc import io
from ccdc.io import EntryReader

print("python=", sys.executable)
print("ccdc=", ccdc.__file__)
print("ccdc_api_version=", getattr(ccdc, "__version__", "unknown"))
# API 3.6+: the installed database, not the latest CSD at API release time.
try:
    print("csd_database_version=", io.csd_version(return_current_version=True))
except Exception:
    print("csd_database_version=", "unknown")
with EntryReader("CSD") as reader:
    print("entries=", len(reader))
```

Record the CSD database version from `ccdc.io.csd_version(return_current_version=True)` when that API is available. Do not treat `ccdc.__version__` or the default `csd_version()` call (latest CSD at API release time) as the installed database version. If the flagged API is missing or fails, record `unknown`; never invent a version. The bundled exporter writes this field as `csd_database_version` in `retrieval_manifest.json`. Verify that the same interpreter can run the bundled exporter.

## Environment boundary

If MolCrysKit is not installed in the CCDC environment, export CIF files there and analyze them in a separate MolCrysKit environment. The CIF plus retrieval manifest is the explicit boundary. Do not copy Python objects or rely on an implicit interpreter switch.
