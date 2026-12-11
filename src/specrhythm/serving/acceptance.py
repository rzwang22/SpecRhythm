"""Measure and summarize verified Draft-token acceptance on frozen S0 main1000."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

from specrhythm.phase4.manifest import atomic_write_json, sha256_file
from specrhythm.phase4.serial import greedy_acceptance
from specrhythm.serving.common import TASKS, digest, integer, read_json, require
from specrhythm.serving.s1_workload import FROZEN, select_subset, verify_s0, write_once
from specrhythm.serving.schema import load_requests

DEFAULT_S0 = Path("tmp/phase-s1-audit/s0-returned/build-a")


def load_main(directory):
    verify_s0(directory)
    rows = load_requests(directory / "main1000.jsonl")
    require(len(rows) == 1000 and all(r.split == "main" for r in rows), "expected main1000")
    return rows


def request_stats(row, record):
    stats = dict(
        request_id=row.request_id,
        task_class=row.task_class,
        prompt_tokens=row.prompt_length,
        maximum_new_tokens=row.maximum_new_tokens,
        status="missing",
        generated_tokens=None,
        proposal_rounds=None,
        proposed_tokens=None,
        accepted_tokens=None,
        rejected_tokens=None,
        acceptance_rate=None,
        finish_reason=None,
    )
    if record is None:
        return stats
    generated, proposed, accepted, count = 1, 0, 0, 0
    rounds = record["rounds"]
    for i, (p, a, c) in enumerate(rounds):
        require(
            integer(p)
            and integer(a)
            and integer(c, 1)
            and a <= p <= min(4, row.maximum_new_tokens - generated - 1)
            and (c == a + 1 or (i == len(rounds) - 1 and c == a == p)),
            f"invalid round accounting for {row.request_id} at {i}",
        )
        proposed += p
        accepted += a
        generated += c
        count += int(p > 0)
    reason = record["finish_reason"]
    require(
        generated <= row.maximum_new_tokens
        and (
            reason in ("eos", "terminal")
            or (reason == "length" and generated == row.maximum_new_tokens)
        ),
        f"invalid completion for {row.request_id}",
    )
    stats.update(
        status="measured" if proposed else "no_proposals",
        generated_tokens=generated,
        proposal_rounds=count,
        proposed_tokens=proposed,
        accepted_tokens=accepted,
        rejected_tokens=proposed - accepted,
        acceptance_rate=accepted / proposed if proposed else None,
        finish_reason=reason,
    )
    return stats


def summarize(stats, task):
    group = [s for s in stats if task == "overall" or s["task_class"] == task]
    done = [s for s in group if s["status"] != "missing"]
    rates = [s["acceptance_rate"] for s in done if s["acceptance_rate"] is not None]
    num = sum(s["accepted_tokens"] for s in done)
    den = sum(s["proposed_tokens"] for s in done)
    return dict(
        task_class=task,
        requests=len(group),
        completed=len(done),
        missing=len(group) - len(done),
        no_proposals=len(done) - len(rates),
        defined_rates=len(rates),
        accepted_tokens=num,
        proposed_tokens=den,
        mean_request_acceptance=statistics.mean(rates) if rates else None,
        token_acceptance=num / den if den else None,
    )


def write_csv(path, records):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def report(rows, records, out):
    stats = [request_stats(row, records.get(row.request_id)) for row in rows]
    tasks = [summarize(stats, name) for name in (*TASKS, "overall")]
    write_csv(out / "per_request.csv", stats)
    write_csv(out / "by_task.csv", tasks)
    overall = tasks[-1]
    summary = dict(complete=overall["missing"] == 0, by_task=tasks)
    atomic_write_json(out / "summary.json", summary)
    print("COMPLETE" if summary["complete"] else "PARTIAL", out)
    for item in tasks:
        rates = [
            "N/A" if item[k] is None else f"{item[k]:.3%}"
            for k in ("mean_request_acceptance", "token_acceptance")
        ]
        print(
            f"{item['task_class']:15} {item['completed']}/{item['requests']} "
            f"request mean={rates[0]} token rate={rates[1]}"
        )
    return summary


def serial_records(rows, path):
    """Read one Phase-4/S1 Serial round stream. Reject mixed/incomplete requests."""
    by_id = {row.request_id: row for row in rows}
    offsets = {r.request_id: r.prompt_length + 1 for r in rows}
    result = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            rid = event["request_id"]
            require(rid in by_id, f"request outside main1000: {rid}")
            item = result.setdefault(rid, {"rounds": [], "finish_reason": None})
            require(
                not item["finish_reason"] and event["round_id"] == len(item["rounds"]),
                f"duplicate, unordered or missing round for {rid}",
            )
            require(
                type(event["terminal"]) is bool
                and event.get("parent_prefix_len", offsets[rid]) == offsets[rid],
                f"invalid Serial prefix or terminal flag for {rid}",
            )
            proposal, delta = event["proposal_token_ids"], event["committed_token_ids"]
            offsets[rid] += len(delta)
            decision = greedy_acceptance(proposal, delta, terminal=event["terminal"])
            require(
                all(event[key] == value for key, value in decision.accounting.items())
                and list(decision.accepted_draft_token_ids) == event["accepted_draft_token_ids"]
                and list(decision.rejected_draft_token_ids) == event["rejected_draft_token_ids"],
                f"invalid verification counts for {rid}",
            )
            item["rounds"].append([len(proposal), event["accepted_draft_tokens"], len(delta)])
            if event["terminal"]:
                item["finish_reason"] = "terminal"
    require(result and all(v["finish_reason"] for v in result.values()), "incomplete Serial log")
    return result


def checkpoints(out, rows, config):
    records = {}
    for row in rows:
        path = out / "requests" / f"{row.request_id}.json"
        if path.exists():
            record = read_json(path)
            require(
                record["request_id"] == row.request_id and record["run"] == digest(config),
                f"checkpoint does not match this run: {path}",
            )
            request_stats(row, record)
            records[row.request_id] = record
    return records


def run(args, rows):
    out = args.output
    runfile = out / "run.json"
    if args.command == "report":
        config = read_json(runfile)
        require(config["main_sha256"] == FROZEN["main1000.jsonl"], "wrong workload")
        records = checkpoints(out, rows, config)
        return report(rows, records, out)
    if args.command == "from-serial":
        records = serial_records(rows, args.events)
        config = dict(source="serial-round-events", events_sha256=sha256_file(args.events))
        pending = ((r, records[r.request_id]) for r in rows if r.request_id in records)
    else:
        from specrhythm.serving.acceptance_hf import measure, setup

        config = setup(args.draft, args.target, rows, args.k)
    config["main_sha256"] = FROZEN["main1000.jsonl"]
    if runfile.exists():
        require(read_json(runfile) == config, "different experiment, choose a new --output")
    else:
        require(not out.exists() or not any(out.iterdir()), "choose an empty --output")
        write_once(runfile, config)
    if args.command == "measure":
        records = checkpoints(out, rows, config)
        chosen = select_subset(rows, dict.fromkeys(TASKS, 1)) if args.smoke else rows
        todo = [r for r in chosen if r.request_id not in records]
        pending = measure(todo, config) if todo else ()
    for row, record in pending:
        stats = request_stats(row, record)
        record.update(request_id=row.request_id, run=digest(config))
        atomic_write_json(out / "requests" / f"{row.request_id}.json", record)
        records[row.request_id] = record
        if args.command == "measure":
            print(
                f"[{len(records)}/{len(rows)}] {row.task_class} {row.request_id} "
                f"{stats['accepted_tokens']}/{stats['proposed_tokens']}",
                flush=True,
            )
            if len(records) % 25 == 0:
                report(rows, records, out)
    return report(rows, records, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s0", type=Path, default=DEFAULT_S0, help="sealed build-a directory")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="verify all 35 checksums and load main1000 without a GPU")
    measure = sub.add_parser("measure", help="run or resume greedy Qwen3 inference")
    measure.add_argument("--draft", required=True, type=Path)
    measure.add_argument("--target", required=True, type=Path)
    measure.add_argument("--k", type=int, choices=range(1, 5), default=4)
    measure.add_argument("--smoke", action="store_true", help="only the first row of each task")
    serial = sub.add_parser("from-serial", help="summarize one Serial round-events.jsonl")
    serial.add_argument("--events", type=Path, required=True)
    report_parser = sub.add_parser("report", help="rebuild CSVs from completed checkpoints")
    for command in (measure, serial, report_parser):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = load_main(args.s0)
    if args.command == "check":
        print("S0 OK", FROZEN["main1000.jsonl"], dict(Counter(r.task_class for r in rows)))
        return
    run(args, rows)


if __name__ == "__main__":
    main()
