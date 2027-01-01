# Osvyn Research

## How many missing scans could erase a model’s lead?

[Check a score export](nodule-review/export.md) · [Inspect the experiment](nodule-review/) · [Test your own comparison](nodule-review/robustness.md)

We changed where a filter samples a CT volume and held the number of samples and model budget fixed. On 178 unseen scans a spherical filter found **125 of 247 reference nodules compared with 108** for the stronger control. Both produced 178 false marks. The filter also missed 12 references the control found.

Then we asked how much that lead depends on individual records. Our exact search removes the same scans from both methods and chooses both cutoffs again. Any 11 removals preserve a lead. A particular set of 12 gives a tie. The [offline viewer](nodule-review/inspect.html) shows the entire removal curve. This is an internal LUNA16 benchmark on supplied candidate locations, for research only. It has no clinical use.

## How much can a near copy change a test score?

[Fix a split](mri-review/split.md) · [Inspect the MRI experiment](mri-review/) · [Verify a model comparison](mri-review/guide.md)

All 484 labeled files had different image digests. Our first split still placed 43 extremely similar pairs across training and evaluation. We identified a larger set of possible relationships, then kept each group together with **108 moves, the minimum at those split sizes**. This concerns our partition of public training data. Image similarities cannot establish patient identity.

We trained eight small U-Nets. In a separate controlled test, access to a near copy raised average overlap by .024, below our .030 target. In the main comparison, reversing two label meanings left two region scores unchanged on every case and reversed the average ranking. The [offline exercise](mri-review/lab.html) explores which imports need verification. Research only, with no clinical use.

## Can a better average hide a worse terrain decision?

[Check a disputed segmentation](terrain-review/limits.md) · [Repeat the cross-rover experiment](terrain-review/) · [See the native mask discrepancy](terrain-review/native.json)

We trained six terrain models on Curiosity images and evaluated them on 204 Opportunity and Spirit images. Local contrast improved average Dice overlap from 0.464 to 0.568, while big-rock overlap fell from 0.098 to 0.039. **The proposed change failed.** The loss persisted even when we let each disputed pixel take any class recorded there.

Our [comparison tool](terrain-review/bounds.py) calculates the widest possible score difference with both models facing the same labels. Giving them different interpretations would leave three class rankings uncertain. Using a shared interpretation settled all four on these predictions. The [study](terrain-review/README.md) includes a local viewer and a separate reconstruction of all 1,171 native annotation files. Research only, with no navigation use.

## Can one move list prove a chess tactic?

[Try three defenses offline](reply-audit/inspect.html) · [Complete your own line](reply-audit/) · [Check the minimum](reply-audit/repair.md)

Of 140 held-out five-ply chess lines, 71 already covered every defense. Our tool added **258 missing instructions** while keeping every supplied attacking move. A second move generator verified each complete strategy. The recorded lines are valid for their original purpose.

We trained three small policies through self-play. A simple heuristic tied the learned method on successful play. When the task required a complete written proof from one search, learned search covered 87.9% of attempts across 96 equally weighted limits vs 78.1% for the strongest alternative. A different method won with only eight expansions.

## Which missing finish could change the ranking?

[Inspect the racing audit](lap-audit/) · [Verify a time window](lap-audit/certificate.md) · [Reproduce the controllers](lap-audit/simulation.md)

We reconstructed 115 three-lap times from 186 autonomous drone logs. **51 depended on an inferred finish. Only one could change the fastest time.** The recording ends about 25 cm before the gate plane. We show the exact timing margin and what remains unknown. This concerns the available evidence for a timing rule, with no claim about an official result.

In a separate simulator, lengthening demanding segments recovered all 157 misses by a learned controller. The conventional tracker was faster. On one unseen course, excluding incomplete records reversed the apparent winner. The study includes an offline viewer for all 483 real lap endings and a tool for deciding which simulated records to check first.

## Can a second photograph hide the first?

[Verify a review list](butterfly-audit/certificate.md) · [Reproduce two diffusion models and the source audit](butterfly-audit/)

We generated 792 controlled edits of held-out Smithsonian images. With the original full images, adding 41 alternate files left 547 correct reviews unchanged. After excluding one edge and allowing small shifts, the same gallery change reduced correct reviews from **507 to 378**. Grouping files by specimen recovered 504. A simpler five-neighbor rule reached 502. The lesson is to test the interaction between alignment and alternate files. Known-source edits cannot establish memorization.

Osvyn's verifier checked the exact grouped list with 35 trusted pair statements among 122 potential comparisons. Publishing the complete list of 41 matches is a strong alternative if the auditor can trust completeness.

## Would your importer turn dogs into cats?

[Run the offline test](label-contract/) · [595 labeled records](label-contract/probe.json) · [Check the minimum](label-contract/proof.md)

Adding one to each compact category number would silently give 19,189 of 36,781 COCO validation annotations a different valid meaning. We selected the **smallest set of whole images that covers all 80 classes twice**. It takes 40 images, compared with 45 and 48 for the greedy methods. The test uses only annotation IDs, image IDs and categories. Losing any one image still leaves an example of every fixed class substitution. The proof is independently checkable with Python. An error specific to one untested object can escape.

We also found [conflicting class definitions](label-contract/README.md) between a public lung-nodule dataset description and its downloadable dictionary. Their readings differ for all 6,694 entries. We recommend holding that conversion pending clarification. The tool also checks explicit mappings across multiple routes. A complete set of separately reviewed tables tied it on the controlled errors.

## Does a good outline guarantee a good measurement?

[Check the source files, reproduce two U-Nets or inspect what the review queue missed](retina-review/)

In an internal study of 102 held-out eye photographs, 15 of the 19 large ratio errors occurred despite at least 90% overlap on the larger outline. Our proposed review rule caught nine flags. The best individual signal caught eight. **The difference failed the planned test.** [Changing one height at a time](retina-review/components.py) helped explain why the queue missed ten cases. This is research on annotation quality only, with no clinical use.

The same archive contains 488 original photographs and 488 annotated display copies. A naive search for duplicate bytes found zero duplicates. Our [offline intake checker](retina-review/intake.py) uses the trusted originals and approved transformations to reject displays, unfamiliar files and test splits that divide a person's two eyes. Blind pixel warnings failed after recompression. [Protocol](retina-review/protocol.md) · [Comparisons and limitations](retina-review/README.md) · [Aggregate results](retina-review/reference.json).

## A new crop can invalidate a pending review

[Check your review queue, simulate a lost reply or inspect an earlier handoff](lineage-handoff/)

A training crop and a test frame can share a recording even if their filenames differ. We built a local tool that checks the whole source group as the request enters the queue. In **192 changed cases per method**, a check limited to requested rows made 48 incorrect entries. Osvyn’s index and a full scan both handled every case correctly. All methods avoided duplicates. The [experiment](lineage-handoff/protocol.md) uses local processes, public recording examples and controlled changes. A separate [transfer check](lineage-handoff/archive-check.md) held back all 851 test stars that also appeared in the original Kepler training files, while allowing 648 other reviews. Source records missing from every snapshot remain invisible.

## A new event can still come from a familiar star

[Read the Kepler study, inspect the failures or check your own model scores](kepler-review/)

We found different events from **851 of 1,499 test stars** in the archived training files. We trained three light-curve classifiers with every test star excluded, evaluated all 1,574 held-out events and tested a review rule. **The rule failed.** A simpler method required 165 fewer reviews and left 16 fewer mistakes. In a separate controlled comparison, exposing the model to other signals from the same stars changed probability scores but left average accuracy unchanged.

[Inspect hidden score ties](kepler-review/plateau.py) with just Python. In a separate experiment, two individual models shared a maximum on 303 events. Adding a third made every average score unique. The [proposed intervention](kepler-review/followup.md) improved probability estimates, but failed the test for a recurring tie. The tool checks each member and the combined score.

In a separate retrospective audit, ranking by disagreement found 31 of 42 documented label differences with 134 reviews. The best alternative found 30. The gap was inconclusive. The release includes a checker for Osvyn’s public split file, a CSV review tool, an independent score replay and a local viewer for individual light curves. Start with the [study protocol](kepler-review/protocol.md) and [unrounded results](kepler-review/reference.json). The research question comes from [Osvyn’s guidance on independent recordings](https://osvyn.net/solutions/evaluation-splits/). No product integration, mission deployment, adoption or planet discovery is claimed.

## Which telemetry alerts reach the operator in time?

[Replay 80 sensor channels, run the streaming detector or inspect the tradeoff](telemetry-watch/)

At 47 of 67 archived SMAP events, our three-predictor rule produced **192 false alerts** vs **952** for the control selected on a different mission. A stronger follow-up control produced **149** with 39 minutes longer mean delay. Removing one group of channels reversed the primary ranking. On one short incident, scoring the peak would have awarded credit even though the alert arrived after the incident ended. The [protocol](telemetry-watch/protocol.md), [results](telemetry-watch/reference.json) and offline viewer expose what changes the decision. These are retrospective comparisons using archived forecasts.

## Six earlier pilot experiments

These examples cover specific checks in dataset review. They do not demonstrate end-to-end medical imaging, production reliability or model leadership. The six-project command below runs only these pilots.

| Decision | What we observed | Evidence |
| --- | --- | --- |
| [How much of a draft split needs to change?](split-repair/) | Exact repair moved 87% fewer rows than a fresh group shuffle. A good greedy rule tied it on 116 of 120 drafts. | Real Kepler groups, simulated drafts |
| [Can a tool safely retry a write?](retry-lab/) | Blind retries created 128 extra events. Stable server keys and checked receipts both avoided duplicates. | Local SQLite writes with controlled faults |
| [Which labels should be reviewed again?](revision-queue/) | A model caught 23 revisions vs 2, yet missed all 18 changes in one direction. It failed the subgroup requirement. | Earlier-to-later Kepler catalog comparison |
| [When should an interrupting gap trigger another alert?](alert-replay/) | At matched recall, two grouping rules tied. Either can hide a separate event. | Archived SMAP predictions, simulated outages |
| [Will two scoring conventions agree?](scan-audit/) | A reference total differed by 5,261 false marks. A different treatment of missing diameters reproduced the count. The planned comparison failed. | Public LUNA16 example, mirrored files |
| [Can one disagreement guide the next review?](contour-review/) | The proposed ranking found 3 of 8 flags using 49 reviews. The uncertainty was too large to justify switching. | Paired PAPILA annotation measurements |

### Reproduce the six pilots

Use CPython 3.11.15 with its standard SQLite module. From the repository root run the following command. No extra Python packages, credentials, GPU or network access are needed after checkout.

```sh
python3.11 -I -B reproduce.py
```

The command runs each project's tests, recomputes its result from bundled inputs and compares every reported field. A successful replay includes rejected scientific predictions. It does not establish model safety, clinical performance or real-world impact. The medical examples concern evaluation and label agreement only.

For a single experiment, enter its directory and run `python3.11 -I -B run.py`. Read the local protocol before interpreting its results. Optional online source checks require curl. Availability and versions of external sources can change. Some inputs are deliberately small derived summaries. Source checks and limitations are in the individual READMEs.

### Citation and corrections

Cite the project, version, exact Git commit and upstream data source. Each directory has citation metadata, a license for original code and separate attribution where datasets have their own terms. Original projects by Osvyn Research. Study design draws on [automated evaluation](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [counterexample testing](https://deepmind.google/blog/identifying-and-eliminating-bugs-in-learned-predictive-models/), [SEAL](https://scale.com/blog/leaderboard) and [MultiChallenge corrections](https://labs.scale.com/blog/multichallenge-update). No affiliation or endorsement is implied.

Report a discrepancy in [Issues](https://github.com/astonliao/osvyn-research/issues) with the commit, expected result and a small artificial case. Please leave sensitive examples, identifiers, private data and credentials out of the report.
