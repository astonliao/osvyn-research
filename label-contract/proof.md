# Why fewer images cannot work

Choose whole image groups. An image counts at most once per class, regardless of how many objects it contains. A group is selected once or omitted. If any single group may disappear, each class must appear in at least two groups. Otherwise deleting the only representative for a class could conceal a fixed recoding of that class. Conversely two groups always leave at least one record for every fixed substitution.

[The witness](witness.json) provides upper bounds. There are 20 images for one copy of each class and 40 for two. [The first bound](cover.py) assigns nonnegative prices to classes. To meet multiplicity m, chosen images must contain total class value at least m times the sum of the prices. More than one unit of value per image is possible. Subtract every image's potential surplus over one, even on images never chosen. Rounding up yields valid lower bounds of 19 and 39.

## Closing the gap

The separate [certificate verifier](certificate.py) considers subproblems. Each internal node [i, yes, no] partitions the possible sets by whether image i is required or forbidden. Leaves list a positive cost unit and 80 nonnegative integer prices in ascending sparse class ID order. Each leaf is checked on all 5,000 images. For a feasible selection, in the units specified by the leaf,

    cost = total class value in selected groups
           + sum(unit minus group value for selected groups)

The first term is at least the total demand value. In the second term include every required group's actual difference and zero from every forbidden group. For each undecided group use the smaller of zero and its difference. This can only decrease the cost. The result exceeds 19 units at each of [seven leaves](tree1.json) for single coverage and exceeds 39 at each of [165 leaves](tree2.json) for double coverage. The image count must be integral. Thus the two selections attain the minima. This argument does not require trusting a solver or a tolerance. A damaged price, missing branch or repeated decision can be checked directly.

Run the full replay in [the guide](README.md) to verify these statements. The certificates and compact inputs were generated after the initial measurement. They strengthen its bound. Independent generation is optional. Use a separate Python 3.11.15 environment with the [two optimizer dependencies](optimizer.txt). Run single threaded with OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS set to 1. Run `python3.11 -B solve.py` to print witnesses and `python3.11 -B generate.py` for proof trees, one per line. Other optima and valid prices are possible. The optimizer used a 28-second limit per LP or integer run for selection. Proof generation happened separately. Both greedy methods use the same incidence matrix and remove redundant selections in reverse order. The weighted one uses integer scores floor(1,000,000 / image frequency).

## Apply the checker to a different problem

Keep [trust.json](trust.json) under separate review. Give each class a unique meaning, explicit human-readable aliases and a code at each stage. Define all permitted translations as named pairs of stages. For a probability output use a named entry under outputs containing node and event in the trust file. The same output in the observed file needs task and column. The column is a decimal class ID string, the event a trusted concept name. The trust graph must be connected. Every route must be complete and one-to-one, without opaque class names or repeated JSON keys. These rules exclude many-to-one mergers, ordinal regression and multilabel outputs.

```sh
python3.11 -B audit.py trust.json account.json --translate transfer ids.json
python3.11 -B audit.py trust.json changed.json
```

The second exits 2 and emits no usable translation. [The proposed manifest](account.json) contains observed class names and task IDs. The checker trims whitespace, collapses repeated spaces and uses Unicode case folding. An unrecognized alias is a hold. Every edge must preserve its trusted concept. Consequently any two paths between the same endpoints agree. A contradiction produces a local witness. You can omit the translation option to inspect only the graph. [Tests](test.py) show examples including a probability column and a false assertion accepted by both sides. A checker cannot establish truth from two declarations written to agree.
