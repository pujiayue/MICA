# Contributing

Use Python 3.12 and `uv sync --frozen --extra dev --link-mode copy`. Changes to
paper protocols require a new protocol ID; never edit a frozen split in place.
Add or update regression tests, run `make test-repro test smoke`, and regenerate
`RELEASE_MANIFEST.json`. Do not commit secrets, gated data, model weights,
Docker layers, trajectories or `runtime/`.
