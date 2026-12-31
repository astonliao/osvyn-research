# Osvyn Research

Small, reproducible benchmarks for people who curate training data and evaluate AI systems. [Osvyn](https://osvyn.net/) works on private training-data review and independent evaluations.

Every project runs offline with the Python standard library. Choose a project below to see its frozen protocol, data attribution, results and failure cases. Each directory includes citation metadata and a license for its original code. Please report errors as GitHub issues using minimal artificial examples. Keep private data, credentials and identifying information out of reports.

* [Split Repair](split-repair/) preserves the exact test size and keeps related examples together. Reproduce 120 draft repairs on Kepler star groups.
* [Retry Lab](retry-lab/) measures duplicate and missing actions when a review tool times out.
* [Alert Replay](alert-replay/) measures how alert grouping changes the apparent burden of spacecraft anomalies.
* [Scan Audit](scan-audit/) reproduces a failed reference check in a public nodule scoring example and tests the effect of an incorrect scan count.
* [Contour Review](contour-review/) tests whether disagreement on one item helps choose the next item for double review. The proposed rule missed five of eight flags.
* [Revision Queue](revision-queue/) fits and tests a model across Kepler catalog releases. It caught more revisions overall while missing every change in one subgroup.
