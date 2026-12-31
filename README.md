# Osvyn Research

How can a team tell whether an AI evaluation deserves its trust? These six small experiments let you check the data, reproduce a comparison and see where a claim fails. They build on [Osvyn’s work on private training-data review](https://osvyn.net/solutions/).

**Start with [Split Repair](split-repair/)** if related examples slipped into both sides of a training split. **Start with [Retry Lab](retry-lab/)** if a tool reported success but performed an action twice.

| Decision | What we observed | Evidence |
| --- | --- | --- |
| [How much of a draft split needs to change?](split-repair/) | Exact repair moved 87% fewer rows than a fresh group shuffle. A good greedy rule tied it on 116 of 120 drafts. | Real Kepler groups, simulated drafts |
| [Can a tool safely retry a write?](retry-lab/) | Blind retries created 128 extra events. Stable server keys and checked receipts both avoided duplicates. | Local SQLite writes with controlled faults |
| [Which labels should be reviewed again?](revision-queue/) | A model caught 23 revisions vs 2, yet missed all 18 changes in one direction. It failed the subgroup requirement. | Earlier-to-later Kepler catalog comparison |
| [When should an interrupting gap trigger another alert?](alert-replay/) | At matched recall, two grouping rules tied. Either can hide a separate event. | Archived SMAP predictions, simulated outages |
| [Will two scoring conventions agree?](scan-audit/) | A reference total differed by 5,261 false marks. A different treatment of missing diameters reproduced the count. The planned comparison failed. | Public LUNA16 example, mirrored files |
| [Can one disagreement guide the next review?](contour-review/) | The proposed ranking found 3 of 8 flags using 49 reviews. The uncertainty was too large to justify switching. | Paired PAPILA annotation measurements |

### Reproduce all six

Use CPython 3.11.15 with its standard SQLite module. From the repository root run the following command. No extra Python packages, credentials, GPU or network access are needed after checkout.

```sh
python3.11 -I -B reproduce.py
```

The command runs each project's tests, recomputes its result from bundled inputs and compares every reported field. A successful replay includes rejected scientific predictions. It does not establish model safety, clinical performance or real-world impact. The medical examples concern evaluation and label agreement only.

For a single experiment, enter its directory and run `python3.11 -I -B run.py`. Read the local protocol before interpreting its results. Optional online source checks require curl. Availability and versions of external sources can change. Some inputs are deliberately small derived summaries. Source checks and limitations are in the individual READMEs.

### Citation and corrections

Cite the project, version, exact Git commit and upstream data source. Each directory has citation metadata, a license for original code and separate attribution where datasets have their own terms. Original projects by Osvyn Research. Study design draws on [automated evaluation](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [counterexample testing](https://deepmind.google/blog/identifying-and-eliminating-bugs-in-learned-predictive-models/), [SEAL](https://scale.com/blog/leaderboard) and [MultiChallenge corrections](https://labs.scale.com/blog/multichallenge-update). No affiliation or endorsement is implied.

Report a discrepancy in [Issues](https://github.com/astonliao/osvyn-research/issues) with the commit, expected result and a small artificial case. Please leave sensitive examples, identifiers, private data and credentials out of the report.
