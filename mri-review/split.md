# Fix a split without changing its size

You have a table of records already assigned to training, development and evaluation. A later audit connects some records by source or transformation. Moving everything to a fresh split may invalidate earlier comparisons. The question here is the minimum number of positions that must change while preserving all three sizes and keeping every connected set together.

### Try it without images

Install the pinned NumPy version. In the study folder run

```sh
printf '%s\n' '{"partition":[0,0,1,1,2,2],"links":[[0,2]]}' > split-example.json
python3 -B groups.py split-example.json
```

In this artificial example the original groups are all of size two. Rows 0 and 2 must travel together. Moving only one row breaks a size requirement. The solver moves two. The returned **assigned** vector is in the original row order. The **bound** ignores capacities. The independently checked **moved** count includes them. Send numeric row positions only. Keep this file and the output local.

For your own data, replace the vector with 0 for fit, 1 for development and 2 for evaluation. Each link is a pair of zero-based positions that must stay together. Linked chains move together even if their endpoints do not touch. Use authoritative lineage, consent and exclusion records before inference from images. Do not transfer the study's thresholds by default. This solver handles small inputs with three nonempty sets, up to 2,000 records and a further memory limit. It refuses impossible sizes. It does not impose label balance or preserve time ordering. If an earlier model saw records that now belong to evaluation, moving rows is insufficient. Start from untouched data and refit before scoring.

### Where the original MRI split failed

The initial [recipe](recipe.md) says to stop for exceptionally similar retained images. A distinct key and a distinct exact image digest for each record passed. The similarity check stopped training. In [all 116,886 pairs](screen.json), 114 disjoint pairs had four-sequence pooled cosine above .999999, despite zero equality matches among the complete decoded intensity arrays. Each corresponding value in the reduced eight-bit grids differed by at most two. Of these pairs, 43 crossed from fit to evaluation, 13 from fit to development and 14 from development to evaluation.

We checked whether sampling every fifth slice caused this appearance. In a [second traversal](native.py) of the whole source, all 114 pairs also exceeded .999999 using normalized averages over every 5×5×5 block. We compared each raw value's zero versus nonzero status at 35,712,000 positions per scan. For 109 of the pairs even this complete spatial pattern was identical. The other five had at most 417 differing positions. The positions are highly dependent and include shared empty areas. Similarity does not determine patient identity. The source's preprocessing could itself contribute to shared structure.

To avoid separating a larger family, we also blocked links based on shared spatial support, including uncertain ones. With the [amended rules](repair.md), 401 links created 292 connected groups. Of those links **149 had all-plane block similarity below .98**. This is a conservative guard, with false groupings possible. Reducing the support threshold from 2,048 to 256 alone yielded 296 groups instead of 292. There can also be missed relationships. No ancestry or duplication finding is asserted about the official challenge test set.

The key-only partition separated 231 of the selected links. It would put 81 of 164 evaluation positions in a family also appearing in fit. We reassigned whole groups before the first gradient update, leaving zero of these links crossing a boundary. The repaired fit, development and evaluation partitions contain 156, 42 and 94 groups respectively.

### Why 108 moves is the minimum on this graph

For each connected group, placing it in the partition containing its most members moves the fewest records. Ignoring capacities, those costs sum to 107. To attain that bound, every group would have to take a locally cheapest placement.

| Forced records if all groups take a cheapest placement | Fit | Development | Evaluation |
| --- | ---: | ---: | ---: |
| Groups with a unique cheapest placement | 203 | 33 | 96 |
| Required totals | 256 | 64 | 164 |

Every remaining tied group has even size. There are 68 of size two, one of size six and one of size ten. Neither 203 nor 33 can reach its required even total by adding even numbers. So 107 is impossible. [The solver](groups.py) constructed an assignment with 108 moves, attaining the next integer. This proves optimality for the stated links and capacities only.

The general algorithm tracks the least cost at each pair of used fit and development sizes. The third size is determined by the number processed. Each step tries placing one whole group in each partition and adds its move cost. Backtracking chooses the partition of every group. A second implementation traverses the graph independently and maximizes retained positions in reverse order on the two smallest bins. [Exhaustive tests](test_groups.py) compare the optimum or infeasibility on 256 small graphs.
