# Can a pending review survive a change to its source group?

**Osvyn Research · local review automation, version 1.0.0**

A reviewer is waiting for a test frame from recording `run03`. A new training crop named `export-19` arrives. The frame, its permission and the task ID are unchanged. The recording now crosses training and test. A duplicate check alone will happily queue that frame once.

This tool checks the source group at the instant a local queue entry is written. It can also flag earlier handoffs affected by a new split or permission decision. The command-line example uses [Osvyn’s public split](https://osvyn.net/edition/solutions/files/evaluation-split.csv) and adds that one deliberate edit. The link between recording and crop reflects [Osvyn’s source lineage example](https://osvyn.net/research/source-lineage/). All permissions here are artificial local review decisions.

## What happened

All five methods avoided duplicate effects and got every unchanged trial right (192 per method, 672 calls each). **Avoiding duplicates still allowed incorrect handoffs.** On the 192 changed trials per method, 96 requests remained eligible. Everything ran locally. The strongest control, a fresh scan of every source at commit, matched the index on decisions and calls.

| Check at commit | Correct / 192 | Valid queued | Wrongly queued | Wrongly blocked | Tool calls | Wall ms, median / p95 | Worker CPU ms, median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rely on initial check | 96 | 96 | 96 | 0 | 672 | 12.95 / 573.20 | 8.02 |
| Reject any revision change | 96 | 0 | 0 | 96 | 768 | 12.91 / 562.66 | 8.27 |
| Check requested items, paths and grants | 144 | 96 | 48 | 0 | 696 | 13.21 / 560.46 | 7.97 |
| Rebuild all source groups | 192 | 96 | 0 | 0 | 720 | 13.55 / 564.79 | 8.48 |
| Osvyn indexed source check | 192 | 96 | 0 | 0 | 720 | 13.38 / 567.75 | 8.43 |

The indexed method completed 50 percentage points more tasks correctly than either the initial check or the revision rule. Paired 95% intervals were +25 to +75 points against each. Against item checks the difference was +25 points (0 to +50). Against full scans it was zero. These are 5,000 bootstrap resamples of the 12 designed families. The four schedules within each task are related. A passed trial includes a justified refusal with no effect and a matching response. All trials resolved within budget. See the [protocol](protocol.md) and [complete results](reference.json).

A missing receipt can require more calls when no row was written. The indexed policy used 192 plan calls, 336 enqueue attempts and 192 lookups on changed trials. Wall time sums these process round trips, including worker startup and scheduling, excluding fixture setup, deliberate snapshot replacement and scoring. **This run was throttled** in short bursts separated by roughly 540 ms pauses. Timings are supplied for transparency only. There is no latency claim. [Observed costs](observations.json) include first-attempt times and rebuild measurements.

**Tradeoff at 15,737 examples.** For each of 12 identical two-source requests, the indexed path made two item lookups and four conflict probes. The full reconstruction read 15,737 source rows. Both require grant checks. These counts describe logical work in these implementations. They do not measure physical I/O or a speedup over every database design. The index shifts work to a complete snapshot rebuild. Setup and replacement took 607 and 603 ms here, including throttling. The shared database occupied 2,420,736 bytes before the requests. The full scan may be adequate for small or rapidly changing datasets.

**Where the check fails.** A truncated update can make an existing conflicting crop disappear. The lower-level replacement API trusts a complete replacement. We reproduced a wrong release under that assumption and added a separate import check requiring explicit acknowledgment of removed IDs. The same case now leaves the conflicting snapshot in place. The checked importer and follow-up report are supplementary, outside the frozen comparison. A crop omitted from every snapshot remains invisible. A permanent withdrawal rule or an obligation to renew approval after any interruption would require different policy.

### Actual archived assignments, revealed in stages

A [separate, known-answer check](archive-check.md) staged the original Kepler test rows first and training rows second. We kept each star's test events together. The sequence of arrival and local grants are simulated. Membership in the original files is real. Of 1,499 pending star-level reviews, **851** acquired a training sibling. The item-only control queued all 851 conflicting reviews. The snapshot guard blocked all 648 valid reviews too. The index queued exactly those 648 and excluded all 851 overlaps. Including validation as well produced 926 conflicting stars and 573 permitted entries. The initial overlap was known from the [earlier audit](../kepler-review/). This checks the tool on a documented failure without making a fresh discovery claim.

For this optional check only, use the [Kepler environment](../kepler-review/requirements.txt) and the original ten hash-verified observation shards. The following steps, from the repository root, regenerate the exact private manifest using that study's reader and run the transfer check. Replace the Python paths if your environments are elsewhere. Choose a new manifest filename. The Kepler loader fetches missing shards from the original source when the cache directory exists.

```sh
mkdir -p kepler-input
(cd kepler-review && .venv/bin/python -B -c 'from pathlib import Path; import lineage; lineage.kepler(Path("../kepler-input"),Path("../published-split.csv"))')
lineage-handoff/.venv/bin/python -B lineage-handoff/archive.py published-split.csv
```

## Reproduce and inspect

Use a standalone, single-threaded CPython 3.11 process on POSIX with fork, SQLite and curl. Tested with CPython 3.11.15 and SQLite 3.50.4. No additional packages, API credentials, GPU or paid services. Run from this directory with a fresh output destination and internet access for the two pinned public inputs.

```sh
python3.11 -m venv --without-pip .venv
.venv/bin/python -B run.py
.venv/bin/python -B casebook.py replay
```

Open `replay/casebook.html` locally. Choose the case where a training sibling appears, then change to an unrelated update. Inspect `replay/episodes.csv` for every trial and `replay/timings.json` for the measured timings. The program checks the complete deterministic result against [reference.json](reference.json) and independently checks the case inventory, status and operation counts. The source files are pinned by SHA-256 in [sources.py](sources.py). A change in the published bytes, including row order, requires investigation. For a second run choose `--directory another-folder`.

For just the worked example, run `python3.11 -B example.py example-output`. This uses the actual command-line tools in separate processes. It creates a small disposable database and an inspection report. A previously queued review stays on the ledger. The report names the new conflicting crop and flags the earlier review. A pending request is refused.

## Use your own local review list

Keep the database, CSV files and inspection reports private. Use a trusted local directory and one authoritative SQLite file per dataset. The only write effect is a local queue record containing IDs and derivation metadata. The tool never delivers media, deletes files, authorizes an external release or changes Osvyn’s service.

1. Export a complete UTF-8 CSV snapshot with the exact header `site,recording_id,example_id,parent_recording_id,partition`. One row per example. Use one parent per recording, one site per lineage, unique example IDs and partitions `train`, `validation` or `test`. A self-parent or terminal ID is a root. The format supports forests up to 64 nodes per chain. IDs must start with an ASCII letter or digit and contain only those characters plus dot, colon, underscore or hyphen. Maximum 127 characters.
2. Prepare a separate explicit local grant CSV headed `root_id,review_allowed`, with one `yes` or `no` per root. Missing grants deny review. An empty permission template conveys no consent. Resolve purpose, identity, expiry, authority and any withdrawal externally.
3. Replace the sample names below with local IDs. Multiple requested examples form one batch. Reuse the same intent ID for one logical decision, including retries after a restart. A different intent can enqueue the same examples again. Calling plan again with an existing ID never creates a new approval.

```sh
python3.11 -B oversight.py local.sqlite refresh split.csv grants.csv --expected 0
python3.11 -B handoff.py local.sqlite plan review-21 run03-frame210
python3.11 -B handoff.py local.sqlite recover review-21
python3.11 -B handoff.py local.sqlite receipt review-21
python3.11 -B oversight.py local.sqlite inspect
```

Use the last observed revision on the next refresh. Inspect the complete export before loading. A missing prior ID blocks the checked refresh unless the exact set of retired IDs is supplied with `--retired file.txt`, one per line. If a refresh fails, the old snapshot remains authoritative. Suspend reviews until the source of truth is reconciled. Do not call the lower-level replacement function on an incomplete export. A first-time omission cannot be detected here.

Exit code 3 means a blocked or unresolved request, a missing receipt, or an inspection requiring follow-up. Read the JSON before taking action. Invalid arguments or input errors require correction. Never assume an ambiguous write failed. Look up the recorded receipt and reuse the same ID. A blocked request can succeed after permission is restored. A receipt describes the historical transaction even after a later withdrawal. Recheck at any subsequent delivery boundary. There is no mechanism here to recall an external copy, authenticate clients, synchronize multiple independent writers across different databases or undo model training.

## What is being tested

The coordinator invokes a planning tool, a queue tool and a receipt tool in fresh local worker processes. One shared authoritative database stores the immutable request binding, the current source snapshot with derived ancestry and an effect ledger. An immediate transaction serializes the final validation with the write. One intent can produce at most one row under that database constraint. A previous receipt wins before a new attempt. Every policy uses the same key, storage and call budget.

The driver exits its own disposable worker before committing or just after committing, without returning a reply. Before-commit loss exercises recovery of a real uncommitted SQLite write. The controller uses the receipt tool after ambiguity and retries up to three writes in total. The benchmark also has normal and double-loss schedules. A separate development test simulates a late reply. The local transport drains a late worker before continuing, so its timeout is a classification of late replies, without a hard execution time bound. No simulated distributed exactly-once guarantee.

The [frozen comparison](protocol.md) covers 12 constructed changes, four disjoint source pairs per family, four schedules, paired unchanged controls and five policies. Public event-to-star relationships come from 96 distinct multi-event targets in the DR24 catalog. Derivations, assignment of splits, grants and all changes in this experiment are constructed. The original catalog was already used in [our Kepler study](../kepler-review/). These new task families are separate from development. The design can expose counterexamples. It cannot estimate how often customers encounter them.

An independent [oracle](oracle.py) constructs connected components from raw source-parent edges and checks the committed payload and revision from disk. The [count audit](audit.py) reconstructs the schedule from the trial table. All code and internal replay are by Osvyn. No LLM or MCP implementation is evaluated. An external runner would need to preserve the authoritative transaction boundary. Network costs, model quality, policy quality, legal sufficiency and third-party reliability remain unmeasured.

## Prior work and attribution

[ShiftGuard](https://arxiv.org/abs/2609.29522) studies the distinction between stale and unsafe actions. [LIMBO](https://arxiv.org/abs/2609.29095), [UndoBench](https://arxiv.org/abs/2610.05622) and [SafeRetry](https://arxiv.org/abs/2612.22975) examine tool effects and recovery. [Reported duplicate writes](https://github.com/microsoft/agent-framework/issues/9204) and [MCP retry discussion](https://github.com/modelcontextprotocol/modelcontextprotocol/issues/3394) illustrate the failure. [SQLite isolation](https://sqlite.org/isolation.html) documents the transaction boundary. Osvyn's contribution is the source-group application, the local tools, the transfer check and the explicit omission and receipt cases. The underlying transaction and idempotency principles are established practice.

[SEAL](https://scale.com/blog/leaderboard) motivated equal workloads. [MultiChallenge](https://labs.scale.com/blog/multichallenge-update) motivated explicit decisions on ambiguous retries and independently verified examples. Report a discrepancy with a commit and a minimal artificial input in [Issues](https://github.com/astonliao/osvyn-research/issues). Keep private review files out of issue reports.

This research uses the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/acknowledge.html), operated by the California Institute of Technology under contract with NASA through the Exoplanet Exploration Program. See [TCE definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_tce_columns.html) and the [archive query interface](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html). Original code is MIT licensed. Public source files remain upstream under their respective terms. No external endorsement or operational deployment is claimed. Cite this release by commit and acknowledge the archive separately.
