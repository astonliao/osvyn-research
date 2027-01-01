# How to verify a list without handing over the entire crosswalk

Suppose two eligible files have distances .10 and .11 to an edit. The next file is .40 away. The file ratio (.91) is unimpressive. If the first two belong to one object, the object ratio is .25. A person reviewing small ratios first could get a different list. The audit verifies who enters the list, including tie handling. It does not certify the origin of a generated image.

## What has to be trusted?

Each row has three *distinct* opaque file IDs in ascending distance order, three distances, and a unique tie key fixed before selection. Files starting with A are originals, B are alternate views. The trusted custodian knows the disjoint matching. Each A may have at most one B, and conversely. There can be unpaired files of either type. Repeated tokens mean the same file, even across gallery contexts. An auditor knows neither the underlying sources nor any further restrictions on which links can coexist. Adopt another model if more than two files can belong to one object. The verifier cannot detect hidden extra files, false distances, untruthful statements or a different matching used during retrieval. The commands below assume an authentic input channel.

The verifier receives the pairs disclosed as related or unrelated, a common cutoff in score and tie order, and the proposed selection. A valid proof must fix every individual decision at the given cutoff in **all** worlds consistent with the statements, even when a different ambiguous pair could be related in each world. Two rows exchanging order inside the accepted set is allowed. This is a certificate for this specific contract. It provides no formal privacy or information-theoretic minimum.

## Why the count is minimal

1. Each uncertain row has exactly two possible scores. If the first two files are linked, the denominator uses distance three. Otherwise it uses distance two. For two zero distances define the ratio as one. Adding a link can only lower the score. Distances three or later cannot denote a third sibling.
2. For the actual selection, consider cutoffs starting at the last selected score and ending just before the first rejected one, both including their tie keys. Only an endpoint of one of the possible scores can change a decision. Examine the left endpoint and all changes in that interval.
3. At a given cutoff an ambiguous pair matters exactly when its two states straddle the boundary. A required **yes** must be stated. Removing that edge from the actual matching preserves all other true statements. A required **no** can be certified either directly or by stating a true match incident on at least one of its endpoints. Without either, the stated positives plus that single edge form a consistent counterexample.
4. For each required no with no true incident link, disclose no. Where incident true links exist, replacing an explicit no by any one of them costs the same and may settle other rows. Force the unique choice when there is only one. For remaining choices construct a graph whose vertices are true links and whose edges are pairs of choices. Selecting an endpoint of every edge is precisely vertex cover. Branch on both endpoints of one uncovered edge, memoize and take the smaller result. Take the least cost over all cutoffs.
5. The verifier needs no optimizer. It checks whether every selected row still passes at its worst possible score and every rejected row still fails at its best. It is linear in input length with hash table lookup. The exact optimizer can be exponential on dense, large graphs. Tests enumerate all consistent matchings and statement subsets in 420 small cases independently.

Even a minimum certificate may disclose *more* than the complete positive list under a different assumption that all unlisted pairs are certified negative. Compare both. A good reason for the certificate is that the auditor need not trust a claim of completeness.

## Use the verifier

With Python 3.9 or later, from this directory run the following. Only the first command needs access to the complete true links. The second can run separately using only the requests and certificate.

```sh
python3 -B proof.py prove example.json links.json > example-proof.json
python3 -B proof.py verify example.json example-proof.json
```

The example is a constructed test. For real inputs use the corresponding `structure-requests.json`, `structure-links.json` and `structure-proof.json` in the reproduced test directory. Disclosing a file ID and the ordering of its nearest neighbors can itself leak information. Do not upload sensitive inputs.
