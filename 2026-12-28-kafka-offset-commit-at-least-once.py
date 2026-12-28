"""Day 37 — Kafka offsets: commit timing decides loss vs duplicates.

Problem
-------
A consumer reads order events, writes each to a table, and crashes
halfway through a batch. On restart some orders are missing — or,
after someone "fixes" that, some orders appear twice. Both come from
the same knob: when the consumer commits its offset.

Lesson
------
An offset commit is a claim: "everything before here is done." The
claim can be made at only two moments relative to the work, and each
has a failure mode:

* Commit BEFORE processing (or let auto-commit fire on its timer
  while a batch is still in flight): crash after the commit but
  before the write, and those events are never redelivered. That is
  at-most-once — silent data loss.
* Commit AFTER processing: crash after the write but before the
  commit, and the batch is redelivered and written again. That is
  at-least-once — duplicates, but nothing lost.

There is no commit timing that gives exactly-once on its own; the
gap between "write" and "commit" is two systems that cannot transact
together. The standard answer is at-least-once delivery plus an
idempotent sink: dedupe on the event's natural key (event_id) at
write time — a Delta MERGE, an upsert, a primary-key constraint —
so a redelivered batch lands as a no-op. Choose duplicates you can
absorb over loss you cannot even detect.

This file mirrors the three timings in pure Python: same batch, same
crash point, three different tables afterwards.
"""

EVENTS = [f"order-{i}" for i in range(1, 9)]  # offsets 0..7
CRASH_AFTER_WRITES = 5  # process dies after writing 5 events


def run(commit_when: str, idempotent_sink: bool = False) -> list:
    """Consume EVENTS, crash mid-batch, restart, finish the batch.

    commit_when: "before" (auto-commit style) or "after" (manual
    commit once the batch is written). Returns the final table.
    """
    table = []
    committed = 0  # next offset to read on (re)start

    def write(event):
        if idempotent_sink and event in table:
            return  # MERGE on event_id: redelivery is a no-op
        table.append(event)

    # First attempt: read the whole batch, write until the crash.
    batch = EVENTS[committed:]
    if commit_when == "before":
        committed += len(batch)  # auto-commit fires on poll/timer
    for i, event in enumerate(batch):
        if i == CRASH_AFTER_WRITES:
            break  # crash: remaining writes never happen
        write(event)
    else:
        committed += len(batch)
    if commit_when == "after":
        # Commit never reached: the crash came first, so the
        # committed offset still points at the batch start.
        pass

    # Restart: resume from the committed offset and finish.
    for event in EVENTS[committed:]:
        write(event)
    return table


if __name__ == "__main__":
    loss = run("before")
    dupes = run("after")
    clean = run("after", idempotent_sink=True)

    # Commit-before: offsets were claimed, writes were not done.
    assert loss == EVENTS[:CRASH_AFTER_WRITES], loss
    # Commit-after: nothing lost, the written prefix lands twice.
    assert sorted(set(dupes)) == EVENTS
    assert len(dupes) == len(EVENTS) + CRASH_AFTER_WRITES, dupes
    # At-least-once + idempotent sink: exactly the batch, once each.
    assert clean == EVENTS, clean

    print("commit before processing ->", loss, "(3 orders lost)")
    print("commit after processing  ->", dupes, "(5 duplicates)")
    print("after + idempotent sink  ->", clean, "(exactly once)")

# Kafka / Spark equivalents:
#   consumer: enable.auto.commit=false; process batch; write sink;
#             consumer.commitSync()   # only after the write returns
#   Structured Streaming does this for you: the checkpoint records
#   offsets per micro-batch and the Delta sink is idempotent by
#   batch id, which is why a restarted stream does not duplicate.
