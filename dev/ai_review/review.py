#!/usr/bin/env python3
#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements.  See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License.  You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""LLM-powered GitHub PR reviewer for Livy. OpenAI-compatible chat API."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

COMMENT_MARKER = "<!-- livy-ai-review:v1 -->"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_API_BASE = "https://api.openai.com/v1"
SKIP_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".woff", ".woff2",
    ".jar", ".class", ".zip", ".gz", ".tar", ".pb", ".parquet",
}
SKIP_PATH_PREFIXES = (
    "docs/assets/",
    "target/",
    ".git/",
)
SOURCE_EXTENSIONS = {".scala", ".java", ".py", ".xml", ".properties", ".conf", ".sh", ".md", ".yaml", ".yml"}


@dataclass
class DiffFile:
    path: str
    patch: str
    added_lines: Set[int]  # 1-based new-file line numbers that are + or modified context eligible


@dataclass
class Finding:
    path: str
    line: int
    severity: str
    confidence: float
    category: str
    title: str
    message: str


def _http_json(
    method: str,
    url: str,
    token: str,
    body: Optional[Dict[str, Any]] = None,
) -> Any:
    data = None
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "livy-ai-pr-review",
    }
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {url}: {err_body}") from e


def _llm_chat(api_base: str, api_key: str, model: str, messages: List[Dict[str, str]]) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {e.code}: {err_body}") from e
    return obj["choices"][0]["message"]["content"]


def parse_patch(path: str, patch: str) -> DiffFile:
    """Parse unified diff patch into add/modify line numbers on the new file."""
    added: Set[int] = set()
    new_line = 0
    for line in patch.splitlines():
        if line.startswith("@@"):
            m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if m:
                new_line = int(m.group(1))
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added.add(new_line)
            new_line += 1
        elif line.startswith("-"):
            pass
        else:
            new_line += 1
    return DiffFile(path=path, patch=patch, added_lines=added)


def should_review_file(path: str, patch: str, max_patch_chars: int) -> bool:
    if any(path.startswith(p) for p in SKIP_PATH_PREFIXES):
        return False
    ext = os.path.splitext(path)[1].lower()
    if ext in SKIP_EXTENSIONS:
        return False
    if ext and ext not in SOURCE_EXTENSIONS and ext not in {".json", ".html", ".css", ".js"}:
        return False
    if len(patch) > max_patch_chars:
        return False
    return True


def chunk_patch(patch: str, max_lines: int = 200) -> List[str]:
    lines = patch.splitlines()
    if len(lines) <= max_lines:
        return [patch]
    chunks: List[str] = []
    i = 0
    while i < len(lines):
        chunk_lines = lines[i : i + max_lines]
        # Keep hunk headers: if we split mid-hunk, start next chunk with last @@ line
        chunks.append("\n".join(chunk_lines))
        i += max_lines - 5  # small overlap for context
    return chunks


def fetch_pr_files(api_root: str, token: str, pr_number: int) -> List[Tuple[str, str]]:
    url = f"{api_root}/pulls/{pr_number}/files?per_page=100"
    files: List[Tuple[str, str]] = []
    while url:
        # pagination via Link header would need lower-level API; loop page param
        page_url = url
        req = urllib.request.Request(
            page_url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            batch = json.loads(resp.read().decode("utf-8"))
            link = resp.headers.get("Link", "")
        for f in batch:
            if f.get("patch"):
                files.append((f["filename"], f["patch"]))
        if 'rel="next"' in link:
            m = re.search(r'<([^>]+)>;\s*rel="next"', link)
            url = m.group(1) if m else ""
        else:
            url = ""
    return files


def load_prompt(prompt_path: str) -> str:
    with open(prompt_path, encoding="utf-8") as fh:
        return fh.read().strip()


def review_chunk(
    system_prompt: str,
    path: str,
    patch_chunk: str,
    api_base: str,
    api_key: str,
    model: str,
) -> List[Finding]:
    schema = {
        "findings": [
            {
                "line": "integer new-file line number",
                "severity": "critical|high|medium|low",
                "confidence": "0.0-1.0",
                "category": "bug|security|performance|spark|resource|minimalism|maintainability",
                "title": "short title",
                "message": "actionable explanation with suggested fix",
            }
        ]
    }
    user_msg = textwrap.dedent(
        f"""\
        File: {path}

        Unified diff chunk:
        ```
        {patch_chunk}
        ```

        JSON schema (return exactly this shape):
        {json.dumps(schema)}
        """
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]
    raw = _llm_chat(api_base, api_key, model, messages)
    obj = json.loads(raw)
    findings: List[Finding] = []
    for item in obj.get("findings", []):
        findings.append(
            Finding(
                path=path,
                line=int(item["line"]),
                severity=str(item.get("severity", "medium")),
                confidence=float(item.get("confidence", 0.5)),
                category=str(item.get("category", "maintainability")),
                title=str(item.get("title", "Review note")),
                message=str(item.get("message", "")),
            )
        )
    return findings


def filter_findings(
    findings: Iterable[Finding],
    diff_files: Dict[str, DiffFile],
    min_confidence: float,
    min_severity: str,
) -> List[Finding]:
    order = {"critical": 4, "high": 3, "medium": 2, "low": 1}
    min_rank = order.get(min_severity, 2)
    out: List[Finding] = []
    seen: Set[Tuple[str, int, str]] = set()
    for f in findings:
        if f.confidence < min_confidence:
            continue
        if order.get(f.severity, 0) < min_rank and not (f.severity == "low" and f.confidence >= 0.9):
            continue
        df = diff_files.get(f.path)
        if not df or f.line not in df.added_lines:
            continue
        key = (f.path, f.line, f.title)
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    out.sort(key=lambda x: (-order.get(x.severity, 0), -x.confidence, x.path, x.line))
    return out[:25]


def format_comment(f: Finding) -> str:
    badge = f.severity.upper()
    return (
        f"{COMMENT_MARKER}\n"
        f"**[{badge}]** ({f.category}, confidence {f.confidence:.2f}) — **{f.title}**\n\n"
        f"{f.message}"
    )


def delete_previous_bot_comments(api_root: str, token: str, pr_number: int, dry_run: bool) -> None:
    issue_url = f"{api_root}/issues/{pr_number}/comments?per_page=100"
    comments = _http_json("GET", issue_url, token)
    for c in comments:
        if COMMENT_MARKER in c.get("body", ""):
            if dry_run:
                print(f"[dry-run] would delete issue comment {c['id']}")
            else:
                _http_json("DELETE", f"{api_root}/issues/comments/{c['id']}", token)

    review_comments = _http_json("GET", f"{api_root}/pulls/{pr_number}/comments?per_page=100", token)
    for c in review_comments:
        if COMMENT_MARKER in c.get("body", ""):
            if dry_run:
                print(f"[dry-run] would delete review comment {c['id']}")
            else:
                _http_json("DELETE", f"{api_root}/pulls/comments/{c['id']}", token)


def submit_review(
    api_root: str,
    token: str,
    pr_number: int,
    commit_sha: str,
    summary: str,
    findings: List[Finding],
    dry_run: bool,
) -> None:
    comments = [
        {
            "path": f.path,
            "line": f.line,
            "side": "RIGHT",
            "body": format_comment(f),
        }
        for f in findings
    ]
    body = f"{COMMENT_MARKER}\n\n{summary}"
    payload = {
        "commit_id": commit_sha,
        "body": body,
        "event": "COMMENT",
        "comments": comments,
    }
    if dry_run:
        print(json.dumps({"dry_run_review": payload}, indent=2))
        return
    _http_json("POST", f"{api_root}/pulls/{pr_number}/reviews", token, payload)


def build_summary(findings: List[Finding]) -> str:
    if not findings:
        return "## AI review summary\n\nNo high-signal issues found on changed lines."
    lines = ["## AI review summary", "", f"**{len(findings)}** inline comment(s) on this revision.", ""]
    for f in findings[:10]:
        lines.append(f"- **{f.severity}** `{f.path}:{f.line}` — {f.title}")
    if len(findings) > 10:
        lines.append(f"- … and {len(findings) - 10} more (see inline).")
    return "\n".join(lines)


def review_from_patches(
    patches: List[Tuple[str, str]],
    prompt_path: str,
    api_base: str,
    api_key: Optional[str],
    model: str,
    max_patch_chars: int,
    min_confidence: float,
    min_severity: str,
    dry_run: bool,
) -> Tuple[List[Finding], Dict[str, DiffFile]]:
    system_prompt = load_prompt(prompt_path)
    diff_files: Dict[str, DiffFile] = {}
    all_findings: List[Finding] = []

    for path, patch in patches:
        if not should_review_file(path, patch, max_patch_chars):
            continue
        diff_files[path] = parse_patch(path, patch)
        for chunk in chunk_patch(patch):
            if dry_run and not api_key:
                print(f"[dry-run] would LLM-review {path} ({len(chunk)} chars)")
                continue
            chunk_findings = review_chunk(system_prompt, path, chunk, api_base, api_key or "", model)
            all_findings.extend(chunk_findings)

    filtered = filter_findings(all_findings, diff_files, min_confidence, min_severity)
    return filtered, diff_files


def main() -> int:
    parser = argparse.ArgumentParser(description="AI PR reviewer for Livy")
    parser.add_argument("--dry-run", action="store_true", help="No GitHub/LLM writes; optional LLM if key set")
    parser.add_argument("--sample-diff", metavar="PATH", help="Review a local unified diff file only")
    parser.add_argument("--prompt", default=os.path.join(os.path.dirname(__file__), "prompt.txt"))
    def _env_float(name: str, default: float) -> float:
        raw = os.environ.get(name) or ""
        return float(raw) if raw else default

    def _env_int(name: str, default: int) -> int:
        raw = os.environ.get(name) or ""
        return int(raw) if raw else default

    parser.add_argument("--min-confidence", type=float, default=_env_float("AI_REVIEW_MIN_CONFIDENCE", 0.75))
    parser.add_argument("--min-severity", default=os.environ.get("AI_REVIEW_MIN_SEVERITY") or "medium")
    parser.add_argument("--max-patch-chars", type=int, default=_env_int("AI_REVIEW_MAX_PATCH_CHARS", 12000))
    args = parser.parse_args()

    def _env(name: str, default: str = "") -> str:
        val = os.environ.get(name)
        return val if val else default

    api_key = _env("LLM_API_KEY") or _env("OPENAI_API_KEY")
    api_base = _env("LLM_API_BASE", DEFAULT_API_BASE)
    model = _env("LLM_MODEL", DEFAULT_MODEL)

    if args.sample_diff:
        with open(args.sample_diff, encoding="utf-8") as fh:
            content = fh.read()
        # Minimal single-file wrapper: expect path in env or default
        path = os.environ.get("SAMPLE_FILE", "example.scala")
        patches = [(path, content)]
        findings, _ = review_from_patches(
            patches, args.prompt, api_base, api_key, model,
            args.max_patch_chars, args.min_confidence, args.min_severity, args.dry_run,
        )
        print(json.dumps([f.__dict__ for f in findings], indent=2))
        return 0

    repo = os.environ.get("GITHUB_REPOSITORY")
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    token = os.environ.get("GITHUB_TOKEN")
    if not repo or not event_path or not token:
        print("GITHUB_REPOSITORY, GITHUB_EVENT_PATH, and GITHUB_TOKEN are required", file=sys.stderr)
        return 2

    with open(event_path, encoding="utf-8") as fh:
        event = json.load(fh)
    pr = event.get("pull_request")
    if not pr:
        print("Not a pull_request event; skipping")
        return 0

    pr_number = pr["number"]
    head_sha = pr["head"]["sha"]
    owner, name = repo.split("/", 1)
    api_root = f"https://api.github.com/repos/{owner}/{name}"

    if args.dry_run and not api_key:
        print("[dry-run] missing LLM key — will fetch diff only")

    patch_list = fetch_pr_files(api_root, token, pr_number)
    findings, _ = review_from_patches(
        patch_list, args.prompt, api_base, api_key, model,
        args.max_patch_chars, args.min_confidence, args.min_severity, args.dry_run,
    )
    summary = build_summary(findings)

    delete_previous_bot_comments(api_root, token, pr_number, dry_run=args.dry_run)
    submit_review(api_root, token, pr_number, head_sha, summary, findings, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())