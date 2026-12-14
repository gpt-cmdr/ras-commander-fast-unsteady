#!/usr/bin/env python3
"""Hold the WL native lane while any release qualify wants the Windows runners.

Runs on a Linux runner before the lane's Windows job is requested. It polls the Actions API and
returns only when no other run of this repository has a queued or running job on a
clb-ci-windows runner, other than WL lane or probe jobs. So the lane never takes a Windows runner
while a qualify (ci.yml windows / release config, release.yml, a q019 gate) is waiting for one.
Exit 1 after --max-wait-min, so the lane gives way instead of queueing ahead.

Reads GITHUB_TOKEN, GITHUB_REPOSITORY, GITHUB_RUN_ID from the environment; prints no token.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

API = "https://api.github.com"
WINDOWS_LABEL = "clb-ci-windows"
OWN_PREFIXES = ("wl lane", "wl runner probe", "wl gate")


def get(path: str) -> dict:
    req = urllib.request.Request(API + path, headers={
        "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def blocking_jobs(repo: str, own_run: int) -> list[str]:
    found = []
    for status in ("queued", "in_progress", "waiting", "pending", "requested"):
        runs = get(f"/repos/{repo}/actions/runs?status={status}&per_page=50").get("workflow_runs", [])
        for run in runs:
            if run["id"] == own_run:
                continue
            jobs = get(f"/repos/{repo}/actions/runs/{run['id']}/jobs?filter=latest&per_page=100").get("jobs", [])
            for job in jobs:
                if job["status"] not in ("queued", "in_progress", "waiting", "pending", "requested"):
                    continue
                labels = job.get("labels") or []
                name = job.get("name", "")
                if WINDOWS_LABEL in labels and not name.lower().startswith(OWN_PREFIXES):
                    found.append(f"run {run['id']} ({run.get('name')} {run.get('event')} {run.get('head_branch')}) "
                                 f"job '{name}' {job['status']}")
    return sorted(set(found))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-wait-min", type=float, default=50)
    ap.add_argument("--poll-s", type=float, default=60)
    a = ap.parse_args()
    repo = os.environ["GITHUB_REPOSITORY"]
    own = int(os.environ["GITHUB_RUN_ID"])
    deadline = time.monotonic() + a.max_wait_min * 60
    while True:
        jobs = blocking_jobs(repo, own)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if not jobs:
            print(f"{stamp} no qualify or other Windows job is waiting or running; the lane may take a runner")
            return 0
        print(f"{stamp} holding for {len(jobs)} Windows job(s):")
        for j in jobs:
            print(f"  {j}")
        if time.monotonic() >= deadline:
            print(f"::error title=WL lane gave way::Windows runners stayed busy with other jobs for "
                  f"{a.max_wait_min} min; nothing was built or solved. Redispatch later.")
            return 1
        sys.stdout.flush()
        time.sleep(a.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
