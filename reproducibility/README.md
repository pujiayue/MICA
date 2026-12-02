# Reproducibility

The [repository README](../README.md) describes environment setup, benchmark
preparation, generation, and official evaluation. Frozen split identities live
under [data/splits](../data/splits/).

The utilities in this directory reconstruct the historical case ledgers, tables,
and audits from the project archive. Use the archived publication snapshot with
its matching `final_logs` sibling when reconstructing a historical result. The
snapshot retains the original evidence mapping, data exports, tool versions, and
SHA-256 manifest. Runtime and trained artifacts are stored with the experiment
records.
