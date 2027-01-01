# When a second photograph hides the source

Osvyn Research. A curator knows which source files a synthetic data supplier may have edited. A reviewer can inspect a limited number of suggested links. Does adding alternate files from the very same objects push correct suggestions out of the queue? Can we verify that queue without transferring the complete crosswalk?

## Population and blind split

Start with Smithsonian NMNH Education images marked CC0 for both media and metadata. Use one 001 image per record among Papilionidae, Nymphalidae, Pieridae, Hesperiidae, Lycaenidae and Riodinidae. Include its Mask file where available. An optional -000001 suffix has no meaning here. Lock 222 numbered views and 41 Mask views from the catalog before scoring. Treat each USNM number as one source. A shared key identifies a record, without implying a particular photographic transform or identity beyond that record.

Use scientific name strings to keep all observations on one side of the split. Of 30 names with alternate views, reserve Colias philodice and the first four other names by SHA-256 for development. Use Siproeta stelenes for development too. Seven thumbnails covering two development names were inspected at intake. Hold out the other 25 alternate-bearing names, with all their records, for final evaluation. Use the remaining names for training. Stop before fitting for identical cross-partition RGB inputs or unresolved close matches (RGB RMS below 3 on the 36 by 24 grid, byte scale). Do not fit or select on any evaluation record. Test probes use only records with a Mask variant. Use the full reference bank for the final audit. Remove final records from the development bank.

## Probes

Train two small unconditional image diffusion networks from scratch on the training partition using paired, fixed budgets. Sample from noise as a qualitative control. For known provenance also apply forward noise to each numbered probe and run deterministic reverse diffusion with each network at three strengths, four repeats each. No generated edit is used for fitting. Disclose seed, budgets, noise levels and metrics in a separate design lock before fitting. Source attribution is known because the edit starts there. An edit need not resemble its starting point. No claim of memorization, copyright infringement or output originality follows.

Use two matched retrieval requests per probe, one with the source in scope and one simulating withdrawal of every view of that same record. Rank the pooled requests and review exactly half. A success is a reviewed, in-scope request with the correct nearest record. Also report false links to absent sources, wrong in-scope suggestions, retrieval ceiling, strength, model and scientific-name breakdowns. The two contexts are a controlled paired challenge, with equal counts by design.

## Frozen decisions

Compare the same perceptual distances on the same data, using the nearest file, nearest divided by second file, nearest divided by mean of the next five, and nearest divided by nearest *other record* as in Lowe's object-aware rule. Lower is earlier. Do not use the requested source key for ranking. Compare the complete gallery with the 001-only gallery using unchanged probes. Also run a raw RGB distance control. Resolve score ties by a stable hash unrelated to source presence.

1. Predict that adding the alternate files reduces correct reviews per 100 for the two-file rule by at least five, with a strictly negative upper paired 95% interval. Check that the grouped rule loses no more than two on the same intervention. Attribute changes to runner-up identity and isolate nearest-file changes.
2. Recommend the grouped rule for this workload only if it beats **all three** alternatives in the augmented gallery by at least five per 100, with positive lower paired limits, both seeds improving and no strength losing more than two. Report each failure. Keep the comparison with absolute distance even if another baseline fails.
3. Seek a verifiable source-link certificate for the exact grouped queue that discloses fewer than half the positive and negative comparisons needed to check every distinct ambiguous first/second pair. Verify independently and include adversarial cases. Describe precisely what a minimum means and all assumptions. No privacy guarantee.

Use 5,000 joint paired cluster bootstrap samples (seed 935), resampling scientific names and reranking at half of the resulting requests. Report percentile 95% uncertainty for differences, conditional on this gallery, training and seeds. Show losses among individual names. Preserve development failures, counterexamples and all scored conditions. Require an observed consequential limitation or useful tested tool for publication. A successful fit alone is insufficient.
