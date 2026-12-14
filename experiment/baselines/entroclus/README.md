# Source provenance

Vendored from the user-supplied `EntropicClustering-main.zip`, `entroclus/` package.
Authors: Jari Peeperkorn, Johannes De Smedt, Jochen De Weerdt.
Paper: Model-driven Stochastic Trace Clustering, DOI 10.1016/j.is.2026.102697.

See `source_manifest.json` for original archive/file hashes and adaptations.
Changes: package-relative imports, normalized line endings, closing the missing
parenthesis in `get_ER`, and uniform seed selection for all-zero weights.
The surrounding adapter records ordering, seeds, bijective activity encoding,
and original-case label expansion.

Integration and commands: `new/ENTROPIC_BASELINE.md` in the project root.
