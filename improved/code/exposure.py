"""Cluster exposure scores of Freund and Mann (March 18, 2026 version), lines 1330 to 1334 of the text:
for each task cluster, the share of the O*NET micro-tasks it contains that Eloundou et al. (2023)
rate as fully or almost fully automatable.

Usage:
    python3 -I exposure.py LABELS.tsv ASSIGNMENT.csv OUT.csv [--column gpt4_automation] [--labels T3,T4]

LABELS.tsv: the public label file of Eloundou et al. (automation_gpt4_human_labels.tsv; columns
gpt4_automation, O*NET-SOC Code, Task ID, Task, Task Type, Title, human_automation).
ASSIGNMENT.csv: any table of micro-task to cluster, with columns task_id and cluster (the paper's
assignment of 18,796 micro-tasks to 38 clusters needs paid model calls and is not built here).

Switches (the paper names neither):
  --column  the label column, default gpt4_automation (human_automation is filled on 100 lines only)
  --labels  the labels counted as "fully or almost fully automatable", default T3,T4 (the rubric
            runs from T0 to T4; T4 is full automation)
Writes OUT.csv (cluster, n_tasks, n_automatable, score) and prints the merge counts.
"""
import argparse
import csv
import sys
from collections import defaultdict


def scores(labels_path, assign_path, column="gpt4_automation", labels=("T3", "T4")):
    lab = {}
    with open(labels_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            lab[str(r["Task ID"]).strip()] = (r.get(column) or "").strip()
    n = defaultdict(int)
    k = defaultdict(int)
    missing = 0
    seen = set()
    with open(assign_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tid = str(r["task_id"]).strip()
            if tid not in lab or lab[tid] == "":
                missing += 1
                continue
            seen.add(tid)
            c = r["cluster"]
            n[c] += 1
            k[c] += lab[tid] in labels
    out = [dict(cluster=c, n_tasks=n[c], n_automatable=k[c], score=k[c] / n[c]) for c in sorted(n)]
    info = dict(assigned_without_label=missing, labelled_not_assigned=len(set(lab) - seen),
                matched=sum(n.values()))
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("assignment")
    ap.add_argument("out")
    ap.add_argument("--column", default="gpt4_automation")
    ap.add_argument("--labels-set", "--labels", dest="labset", default="T3,T4")
    a = ap.parse_args()
    out, info = scores(a.labels, a.assignment, a.column, tuple(x.strip() for x in a.labset.split(",")))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cluster", "n_tasks", "n_automatable", "score"])
        w.writeheader()
        for r in out:
            w.writerow({**r, "score": f"{r['score']:.6f}"})
    print(f"matched {info['matched']}; assigned but unlabelled {info['assigned_without_label']}; "
          f"labelled but not assigned {info['labelled_not_assigned']}", file=sys.stderr)


if __name__ == "__main__":
    main()
