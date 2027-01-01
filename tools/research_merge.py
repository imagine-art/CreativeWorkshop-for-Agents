"""Merge per-domain research into the catalog and the coverage map.

    .venv/bin/python tools/research_merge.py <research-dir-with-*.json>

Input: one JSON per domain (shape: docs/research/README.md). Output:
  catalog/projects/<host>/<owner>/<repo>.yaml   one entry per project looked at
  docs/research/utilities.yaml                  every researched utility → its one implementation
  docs/research/coverage.md                     fewest projects, most utilities; gaps; risks

Rules applied while merging:
  - one implementation per utility: if two domains proposed the same utility with different
    projects, the project that covers more utilities overall wins; the other is recorded as
    `could_add` (a decision log is written to coverage.md)
  - docs/research/decisions.yaml is applied last: merged duplicates, reassignments to projects
    already chosen (fewest projects), and utilities implemented as recipes of other utilities
  - integrated catalog entries (status integrated/certified) are never overwritten
"""
import collections
import datetime
import glob
import json
import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TODAY = datetime.date.today().isoformat()
COPYLEFT = ("GPL", "AGPL", "LGPL", "MPL")


def norm(source):
    return source.strip().rstrip("/").lower().removeprefix("https://").removeprefix("http://")


def source_path(source):
    """The host/path part of a source, with either scheme removed and the original case kept for file paths."""
    return re.sub(r"^https?://", "", source.strip().rstrip("/"), flags=re.IGNORECASE)


def load(folder):
    domains = []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(path, encoding="utf-8-sig") as f:
            domains.append(json.load(f))
    return domains


def merge(domains):
    projects, utilities, decisions = {}, {}, []
    for d in domains:
        for p in d["projects"]:
            key = norm(p["source"])
            cur = projects.setdefault(key, {**p, "source": p["source"].strip().rstrip("/"), "covers": [], "could_add": [],
                                            "domains": [], "reasons": [], "role": "considered"})
            cur["domains"].append(d["domain"])
            cur["reasons"].append(f"{d['domain']}: {p.get('reason', '')}".strip())
            cur["could_add"] = sorted(set(cur["could_add"]) | set(p.get("could_add") or []))
            if p.get("role") == "chosen":
                cur["role"] = "chosen"
            for field in ("weights_license", "risks", "install", "integration"):
                if p.get(field) and not cur.get(field):
                    cur[field] = p[field]
        for u in d["utilities"]:
            u = {**u, "domain": d["domain"], "covered_by": norm(u["covered_by"]) if u.get("covered_by") else None}
            utilities.setdefault(u["id"], []).append(u)

    breadth = collections.Counter(u["covered_by"] for us in utilities.values() for u in us if u["covered_by"])
    final = {}
    for uid, proposals in utilities.items():
        covered = [u for u in proposals if u["covered_by"]]
        if not covered:
            final[uid] = proposals[0]
            continue
        best = max(covered, key=lambda u: (breadth[u["covered_by"]], {"high": 2, "medium": 1}.get(u.get("confidence"), 0)))
        final[uid] = best
        losers = {u["covered_by"] for u in covered} - {best["covered_by"]}
        for loser in losers:
            projects[loser]["could_add"] = sorted(set(projects[loser]["could_add"]) | {uid})
            decisions.append(f"`{uid}` → **{projects[best['covered_by']].get('name')}** "
                             f"(instead of {projects[loser].get('name')}): covers more utilities overall")
    return projects, final, decisions


def apply_decisions(path, projects, final, log):
    """Apply docs/research/decisions.yaml: the reconciliations a human (or architect) decided."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        d = yaml.safe_load(f) or {}
    for m in d.get("merge") or []:
        if m["drop"] in final:
            dropped = final.pop(m["drop"])
            if m["keep"] not in final:
                final[m["keep"]] = {**dropped, "id": m["keep"]}
            log.append(f"`{m['drop']}` merged into `{m['keep']}`: {m['why']}")
    for r in d.get("reassign") or []:
        u = final.get(r["utility"])
        if u is None:
            raise SystemExit(f"decisions.yaml: unknown utility {r['utility']}")
        target, before = norm(r["to"]), u["covered_by"]
        if target not in projects:
            raise SystemExit(f"decisions.yaml: {r['to']} is not a researched project")
        if before and before != target:
            projects[before]["could_add"] = sorted(set(projects[before]["could_add"]) | {r["utility"]})
        final[r["utility"]] = {**u, "covered_by": target, "how": r.get("how", u.get("how")), "confidence": "high"}
        log.append(f"`{r['utility']}` → **{projects[target].get('name')}**"
                   f"{' (instead of ' + projects[before].get('name') + ')' if before and before != target else ''}: {r['why']}")
    for c in d.get("compose") or []:
        u = final.get(c["utility"])
        if u is None:
            raise SystemExit(f"decisions.yaml: unknown utility {c['utility']}")
        missing = [s for s in c["steps"] if s not in final]
        if missing:
            raise SystemExit(f"decisions.yaml: {c['utility']} is composed of unknown utilities {missing}")
        before = u["covered_by"]
        if before:
            projects[before]["could_add"] = sorted(set(projects[before]["could_add"]) | {c["utility"]})
        final[c["utility"]] = {**u, "covered_by": None, "composed_of": c["steps"],
                               "how": "recipe: " + " → ".join(c["steps"]), "confidence": "high"}
        log.append(f"`{c['utility']}` is a recipe: {' → '.join(c['steps'])}. {c['why']}")
    for uid, title in (d.get("titles") or {}).items():
        if uid not in final:
            raise SystemExit(f"decisions.yaml: title for unknown utility {uid}")
        final[uid] = {**final[uid], "title": title}
    return d.get("notes") or []


def finalize(projects, final):
    for key, p in projects.items():
        p["covers"] = sorted(uid for uid, u in final.items() if u["covered_by"] == key)
        p["role"] = "chosen" if p["covers"] else "considered"
        p["could_add"] = sorted(set(p["could_add"]) - set(p["covers"]))


def catalog_path(source):
    parts = source.split("/")
    host = parts[0]
    rest = parts[1:] or [host]
    return os.path.join(ROOT, "catalog", "projects", host, *rest[:-1], rest[-1] + ".yaml")


def write_catalog(projects):
    written = skipped = 0
    for key, p in sorted(projects.items()):
        path = catalog_path(source_path(p["source"]))
        if os.path.exists(path):
            with open(path, encoding="utf-8-sig") as f:
                existing = yaml.safe_load(f) or {}
            if existing.get("status") in ("integrated", "certified"):
                skipped += 1
                continue
        entry = {
            "source": source_path(p["source"]),
            "name": p.get("name"),
            "discovered": TODAY,
            "via": [f"research:{d}" for d in sorted(set(p["domains"]))],
            "language": p.get("language"),
            "license": p.get("license"),
            "weights_license": p.get("weights_license"),
            "forms": p.get("forms"),
            "integration": p.get("integration"),
            "install": p.get("install"),
            "activity": p.get("activity"),
            "status": "triaged",
            "selected_for": p["covers"] or None,
            "could_add": p["could_add"] or None,
            "notes": " | ".join(r for r in p["reasons"] if r) or None,
            "risks": p.get("risks") or None,
        }
        entry = {k: v for k, v in entry.items() if v not in (None, [], "")}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            yaml.safe_dump(entry, f, sort_keys=False, allow_unicode=True, width=100)
        written += 1
    return written, skipped


def is_copyleft(license_id):
    lic = (license_id or "").upper()
    return any(tag in lic for tag in COPYLEFT)


def restricted_weights(weights):
    w = (weights or "").lower()
    return any(tag in w for tag in ("non-commercial", "noncommercial", "-nc", " nc", "research", "openrail"))


def write_utilities(final):
    rows = []
    for uid in sorted(final):
        u = final[uid]
        rows.append({"id": uid, "title": u.get("title"), "summary": u.get("summary"), "input": u.get("input"), "output": u.get("output"),
                     "priority": u.get("priority"),
                     "implementation": u["covered_by"] or ("recipe" if u.get("composed_of") else None),
                     "composed_of": u.get("composed_of"), "how": u.get("how"),
                     "confidence": u.get("confidence")})
        if not rows[-1]["title"]:
            del rows[-1]["title"]
    with open(os.path.join(ROOT, "docs", "research", "utilities.yaml"), "w", encoding="utf-8", newline="\n") as f:
        f.write("# Every researched utility and the one project chosen to implement it.\n"
                "# Generated by tools/research_merge.py. The backlog for spec/ and providers/.\n")
        yaml.safe_dump({"utilities": rows}, f, sort_keys=False, allow_unicode=True, width=110)


def is_covered(u):
    return bool(u["covered_by"] or u.get("composed_of"))


def write_coverage(domains, projects, final, decisions, notes):
    by_domain = collections.defaultdict(list)
    for uid, u in final.items():
        by_domain[u["domain"]].append(u)
    chosen = sorted((p for p in projects.values() if p["role"] == "chosen"), key=lambda p: (-len(p["covers"]), p["name"] or ""))
    total = len(final)
    covered = sum(1 for u in final.values() if is_covered(u))
    composed = sum(1 for u in final.values() if u.get("composed_of"))
    p0 = [u for u in final.values() if u.get("priority") == "P0"]
    p0_cov = sum(1 for u in p0 if is_covered(u))

    out = ["# Coverage map", "",
           f"Generated by `tools/research_merge.py` on {TODAY} from the domain research in this folder.", "",
           f"**{covered} of {total} utilities covered by {len(chosen)} projects** "
           f"({composed} of them as recipes of other utilities) · "
           f"P0 (everyday): {p0_cov} of {len(p0)} · gaps: {total - covered}", "",
           "## By domain", "", "| Domain | Utilities | P0 · P1 · P2 | Covered | Research |", "|---|---|---|---|---|"]
    for d in domains:
        us = by_domain[d["domain"]]
        pr = collections.Counter(u.get("priority") for u in us)
        out.append(f"| {d['domain']} | {len(us)} | {pr['P0']} · {pr['P1']} · {pr['P2']} | "
                   f"{sum(1 for u in us if is_covered(u))} | [{d['domain']}.md]({d['domain']}.md) |")

    out += ["", "## Fewest projects, most utilities", "",
            "Integration order follows this table: projects that unlock the most everyday (P0) utilities first.", "",
            "| # | Project | License | Utilities | P0 | Domains | Risks |", "|---|---|---|---|---|---|---|"]
    ranked = sorted(chosen, key=lambda p: (-sum(1 for u in p["covers"] if final[u].get("priority") == "P0"), -len(p["covers"])))
    for i, p in enumerate(ranked, 1):
        p0n = sum(1 for u in p["covers"] if final[u].get("priority") == "P0")
        lic = p.get("license") or "?"
        if p.get("weights_license"):
            lic += f" · weights: {p['weights_license']}"
        risk = (p.get("risks") or "").replace("|", "/")
        out.append(f"| {i} | [{p.get('name') or p['source']}](https://{source_path(p['source'])}) | {lic} | "
                   f"{len(p['covers'])} | {p0n} | {', '.join(sorted(set(p['domains'])))} | {risk} |")

    gaps = sorted((u for u in final.values() if not is_covered(u)), key=lambda u: (u.get("priority") or "P9", u["id"]))
    out += ["", "## Gaps: no good open-source option yet", ""]
    gap_notes = {g["id"]: g.get("why", "") for d in domains for g in d.get("gaps", [])}
    out += [f"- `{u['id']}` ({u.get('priority')}): {u.get('summary', '')} {('*' + gap_notes[u['id']] + '*') if gap_notes.get(u['id']) else ''}".rstrip()
            for u in gaps] or ["- none"]

    flagged = [p for p in chosen if is_copyleft(p.get("license")) or restricted_weights(p.get("weights_license"))]
    out += ["", "## License watch-list (chosen projects)", "",
            "Copyleft tools are only ever called across a process boundary (CLI or separate process), never linked. "
            "Model weights are checked separately from code.", ""]
    out += [f"- **{p.get('name')}**: {p.get('license')}{' · weights: ' + p['weights_license'] if p.get('weights_license') else ''}"
            for p in flagged] or ["- none"]

    out += ["", "## Reconciliation decisions", "",
            "Applied on top of the domain research ([decisions.yaml](decisions.yaml)): one implementation per "
            "utility, as few projects as possible.", ""]
    out += [f"- {line}" for line in decisions] or ["- none"]
    out += ["", "## Project-wide decisions", ""]
    out += [f"- **{n['decision']}** {' '.join(n['why'].split())}" for n in notes] or ["- none"]

    notes = [(d["domain"], d.get("taxonomy_notes")) for d in domains if d.get("taxonomy_notes")]
    out += ["", "## Taxonomy notes from the research", ""] + [f"- **{dom}**: {n}" for dom, n in notes]
    with open(os.path.join(ROOT, "docs", "research", "coverage.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    return covered, total, len(chosen)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    domains = load(sys.argv[1])
    projects, final, decisions = merge(domains)
    notes = apply_decisions(os.path.join(ROOT, "docs", "research", "decisions.yaml"), projects, final, decisions)
    finalize(projects, final)
    written, skipped = write_catalog(projects)
    write_utilities(final)
    covered, total, n = write_coverage(domains, projects, final, decisions, notes)
    print(f"✓ {len(domains)} domains · {total} utilities · {covered} covered by {n} projects · "
          f"{len(decisions)} cross-domain decisions · catalog: {written} written, {skipped} integrated kept")
