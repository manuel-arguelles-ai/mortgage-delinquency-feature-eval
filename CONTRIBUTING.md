# Contributing

Issues and pull requests are welcome, especially for:

- keeping `docs/en/` in sync when the Spanish reports are regenerated;
- a local (non-Databricks) path to run the pipeline on the public panel;
- new leakage cases for `tests/test_guarda.py` and `tests/test_corte_t.py`. A check that cannot fail is not a check, so a new guard needs a seeded defect it catches.

Before opening a pull request:

```bash
make install
make test
```

Please keep claims proportional to the evidence: a result is reported with its paired difference, its interval and the number of seeds, and a negative result is a result.
Never commit loan-level data or credentials.
