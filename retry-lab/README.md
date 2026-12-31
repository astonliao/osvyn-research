# Retry Lab

**Osvyn Research** · v1.0.0 · A local experiment for engineers who let agents write review decisions.

A reviewer records a label, the tool commits it, and the response disappears. A second call can add a second event. Deduplicating by content has the opposite failure. It can collapse two legitimate votes. This harness lets you inspect both problems without sending any messages, modifying external systems or using an AI API.

### Reproduce

Use CPython 3.11.15 with its standard SQLite module. No dependencies to install. From this directory run the full matrix with one command.

```sh
python3.11 -I -B run.py
```

Run `python3.11 -I -B executor.py` for one lost acknowledgment using [the example](example.json). Blind retry leaves two rows. A checked receipt leaves one. Both report success after two calls. The stop policy has one effect and no confirmation. Tests including rollback, two simultaneous writers, conflicting reuse and three consecutive lost acknowledgments run with `python3.11 -I -B test.py`.

### How to read the result

Each of five policies receives the same 192 work orders spanning eight held-out operation names, six fault schedules and four requests. We actually write and count SQLite rows. The work orders, connection failures, server behavior and timing model are synthetic. All the operation families share a database contract. No LLM, network, MCP server or third-party API is scored.

| Policy | Confirmed exactly once | Extra events | Missing | False success | Calls | Mean modeled ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retry blindly | 64 | 128 | 32 | 0 | 448 | 160 |
| Stop after uncertainty | 32 | 0 | 96 | 0 | 192 | 85.33 |
| Match by payload | 120 | 0 | 72 | 40 | 448 | 160 |
| Stable server key | 160 | 0 | 32 | 0 | 448 | 160 |
| Checked receipt | 160 | 0 | 32 | 0 | 448 | 160 |

Blind retry and a checked receipt both acknowledged 160 tasks with a matching row. Checking for extras changes the conclusion. The receipt gained 50 percentage points for confirmation with one effect vs blind retry. The paired 95% family bootstrap interval is [50, 50] points because every family faces identical schedules and logic. That interval conveys **no information about deployment risk**. The full matrix ran locally in 0.48 s on one test machine. Costs count calls. Timing per simulated call is fixed at 12 ms for a response and 100 ms for a timeout.

The checked approach tied native per-intent support on all valid cases. Use an existing server guarantee where available. Our native comparator implements key lookup only. For a changed payload under an old key it returns a stale result. The checked version rejects the conflict. Real providers can also enforce that check. All 32 exhausted work orders failed before commit for each retry policy. An exhausted caller can also be uncertain after a successful write. See the separate lost-response regression.

### Scope and reuse

Keep the same intent identifier across restarts, scope it to a tenant and use a new identifier for a new request even if the payload repeats. In this example, the effect and receipt share one transaction. A remote side effect cannot be made atomic with a local SQLite row by this pattern. Losing the intent, expiring receipts too soon or changing request normalization can invalidate it. Test a real adapter by checking its authoritative effect store, with authorization and isolated fixtures.

[Protocol](protocol.md) · [All case counts and paired intervals](results.json) · [MCP discussion](https://github.com/modelcontextprotocol/modelcontextprotocol/issues/3394) · [Microsoft issue](https://github.com/microsoft/agent-framework/issues/9204) · [Prior reproducer](https://github.com/brianhliou/mcp-retry-repro) · [Existing idempotency semantics](https://docs.stripe.com/api/idempotent_requests)

Original MIT code and artificial examples. Credit Osvyn Research and cite the commit. The [agent harness prompt](https://www.instagram.com/reel/DhnMk9ah_2R/) was suggested by @dylanc0des.
