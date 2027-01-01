# What would the solver do if Black played something else?

Osvyn Research · A tool to turn one recorded chess line into a checkable answer against **every legal defense**, with a benchmark of the search needed to produce an answer unaided.

In a development puzzle, White plays Bxf6+. The record shows the black rook taking that bishop. Black could also take it with the queen or move the king. The [recorded answer](line.json) has three White instructions. A [complete answer](example.json) needs five. Download and open [the offline board](inspect.html) to play through each defense, then change the search budget to see which solver produces the most complete answers.

In 140 held-out positions, **71 recorded lines were already complete**. Our tool added the 258 missing response instructions needed to cover the other 69. It preserved every recorded attacking move. A second calculation verified that 678 total instructions is the minimum for these starting attacks in a tree with a separate entry for each move history. The original puzzles are valid single lines. A training team offering a guarantee against every reply needs stronger evidence.

## Check or extend a line locally

Use CPython 3.11.15 and the pinned [chess package](requirements.txt). These three commands after setup work offline.

```sh
python3.11 -m venv --without-pip .venv
. .venv/bin/activate
uv pip install --python .venv/bin/python --require-hashes -r requirements.txt
uv pip check --python .venv/bin/python
python -B certificate.py --check example.json
python -B repair.py line.json completed.json
python -B certificate.py --check completed.json
```

The example yields five attacking instructions and three terminal mates. The file must be new. To check your own tactical record, supply a legal standard chess FEN **after** the setup move, followed by the five UCI moves in a JSON list called `line`. See [the example](line.json). The last move must deliver mate. Limits are deliberate. No variants, repetition history, draw claims or general game adjudication. The checker rejects an omitted defense, illegal move, unresolved branch, duplicate key or unused instruction. A plausible line ending in mate can be impossible to complete if an opponent can avoid it. The [regression suite](test_repair.py) includes that case.

To ask for a proof without supplying moves, try this example. It downloads the pinned data and C++ header, compiles a fixed depth-first solver and checks its output independently. A budget failure leaves the question open.

```sh
python -B certificate.py --fen 'rnb2r2/bpp1q1k1/p2p1nP1/3Pp1B1/7Q/P2B2P1/1PP2P1P/R4RK1 w - - 0 22' --budget 4096 --output solved.json
python -B certificate.py --check solved.json
```

## Did learning improve play?

**The primary prediction failed.** On 140 main test positions from 112 opening groups, with three seeds, learned search with explicit proofs solved 411 of 420 attempts. Standard learned search solved 409. The change was +0.48 percentage points with a paired 95% interval of 0 to +1.56. Fixed heuristic search without learning also solved 411. Only four of 140 prescribed attacks started without giving check. The two extra successes both came from this small subgroup.

Our prediction of hidden failures also failed. Across five methods, every success under the recorded-line rule survived the full defense test when the solver could search again after each reply. Every prescribed first attack admitted a winning continuation against each defense, 306 first replies in total. **The absence of a written answer and inability to play it are different findings.** No source puzzle error follows from our results.

## Can the solver provide a proof on its first search?

We added this comparison after seeing development results and before test scoring. The solver receives only the starting board. It must return a complete strategy from a single search, with no new decisions after seeing what an opponent picked. Our independent verifier uses a different move generator to check each proof. The test counts a success only after every legal defense ends in checkmate within the limit.

| Search | 8 expansions | 16 | 96 | Mean coverage across limits 1 to 96 |
|---|---:|---:|---:|---:|
| Learned, with proof tracking | 225 | 365 | 411 | 87.87% |
| Fixed, with proof tracking | 111 | 225 | 402 | 78.09% |
| Fixed depth first | 198 | 270 | 396 | 73.82% |
| Learned depth first | **234** | 259 | 391 | 71.81% |
| Proof number with delayed initialization | 147 | 210 | 360 | 59.98% |
| Conventional proof number, added later | 150 | 174 | 381 | 64.87% |
| Conventional with learned ordering, added later | 141 | 155 | 376 | 63.21% |

Every count is out of 420. Deterministic controls repeat on identical boards. Each opening stays together in all 5,000 resamples. Averaging over all 96 equally weighted limits, the learned method with proof tracking led the strongest alternative by **9.78 percentage points**. The paired interval for the smallest advantage across rivals was **7.45 to 12.32 points**. All three seeds had positive changes. The separate 35-position transfer test using the last five plies of longer puzzles gave +10.58 points [1.56, 16.63] against the strongest transfer rival. These suffixes come from the same corpus.

At eight expansions, learned depth-first search wins. A team with that limit could make the wrong choice by looking only at the average. Over all main trials up to 96 expansions, learned proof tracking expanded 5,301 positions, generated 103,823 actions and checked 7,586 checking continuations. The fixed version expanded 9,237 positions, generated 194,490 actions and checked 16,125 continuations. These counts exclude independent verification and training. They cannot establish a wall-clock advantage.

## Where the search failed

The learned proof method failed at the same three quiet starts in every seed. On row 6292, even supplying the correct first move left the solver unable to finish within 96 expansions. An exhaustive search constructed a valid 63-instruction answer whose proof tree requires only 67 expansions under our rules. The extra work came from discovering the right responses. Supplying the initial move recovered the other six failures. Increasing the limit without giving any answer rescued five of nine at 384 and all nine at 1,536. These checks used the observed failures and are exploratory.

The initial proof-number rival left the cost at one until the next visit to an expanded position. [Additional checks](audit.md) set its costs at expansion, increasing its 96-position success count from 360 to 381. Both results remain visible. The strongest competitor and the conclusion for average proof coverage were unchanged.

[Reproduce the complete study](sources.md) · [Initial protocol](protocol.md) · [Search rules](design.md) · [Secondary comparison](certificates.md) · [Completion proof](repair.md) · [Held-out policy results](test-results.json) · [Proof curves](test-plans.json) · [Extra controls](controls.json) · [Minimum counts](bound.json) · [Completion results](repair.json)
