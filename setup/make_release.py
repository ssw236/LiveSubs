"""Makes a LiveSubs release. Run by .github/workflows/release.yml on GitHub:

    python setup/make_release.py next              prints the new version number
    python setup/make_release.py stamp 1.4.0       writes it into livesubs.pyw and the installer
    python setup/make_release.py files 1.4.0 dist  LiveSubs.zip, LiveSubs.exe and update.json in dist/
    python setup/make_release.py notes 1.4.0 dist  the release notes, in dist/notes.md

How the version goes up, from the commits since the last release (their first line):
  "feat: ..." (or "release: ..." on its own)   1.3.0 -> 1.4.0
  "fix: ..." and anything else                 1.3.0 -> 1.3.1
  "feat!: ..." or "BREAKING CHANGE" anywhere   1.3.0 -> 2.0.0
The very first release keeps the version already in livesubs.pyw.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get("GITHUB_REPOSITORY", "ssw236/LiveSubs")
# in the download: everything git keeps, except what's only for building and for the GitHub page
LEAVE_OUT = (".github/", "images/", "setup/", ".gitattributes", ".gitignore")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout


def current_version():
    with open(os.path.join(ROOT, "livesubs.pyw"), encoding="utf-8") as f:
        return re.search(r'^VERSION = "(\d+\.\d+\.\d+)"', f.read(), re.M).group(1)


def last_tag():
    return git("describe", "--tags", "--abbrev=0", "--match", "v*.*.*").strip()


def commits_since(tag):
    """[(sha, kind, subject, body)] since the tag (newest first); only the newest commit if there's no tag."""
    out = git("log", "--format=%H%x1f%s%x1f%b%x1e", f"{tag}..HEAD" if tag else "-1")
    found = []
    for rec in out.split("\x1e"):
        if "\x1f" not in rec:
            continue
        sha, subject, body = rec.strip("\n").split("\x1f", 2)
        kind, text = "other", subject
        m = re.match(r"release:\s*(.*)", subject, re.I)
        if m:
            kind, text = "feat", m.group(1)
        m = re.match(r"(\w+)(\([^)]*\))?(!?):\s*(.*)", text)
        if m:
            kind = m.group(1).lower() + m.group(3)
            text = m.group(4)
        found.append((sha, kind, text, body))
    return found


def next_version():
    tag = last_tag()
    now = current_version()
    if not tag:
        return now
    major, minor, patch = (int(x) for x in re.findall(r"\d+", tag)[:3])
    commits = commits_since(tag)
    if any(k.endswith("!") or "BREAKING CHANGE" in b for _, k, _, b in commits):
        return f"{major + 1}.0.0"
    if any(k.rstrip("!") == "feat" for _, k, _, _ in commits):
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def stamp(version):
    def edit(rel, pattern, new):
        path = os.path.join(ROOT, rel)
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        text, n = re.subn(pattern, new, text, count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"couldn't find the version in {rel}")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)

    edit("livesubs.pyw", r'^VERSION = "[^"]*"', f'VERSION = "{version}"')
    edit("setup/LiveSubsSetup.cs", r'AssemblyVersion\("[^"]*"\)', f'AssemblyVersion("{version}.0")')


def entry(path):
    with open(path, "rb") as f:
        data = f.read()
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def files(version, out):
    os.makedirs(out, exist_ok=True)
    names = [n for n in git("ls-files", "-z").split("\0") if n and not n.startswith(LEAVE_OUT)]
    if "LiveSubs.exe" not in names:
        names.append("LiveSubs.exe")  # built by setup/build.bat just before this
    zpath = os.path.join(out, "LiveSubs.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(names):
            src = os.path.join(ROOT, *name.split("/"))
            info = zipfile.ZipInfo("LiveSubs/" + name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(src, "rb") as f:
                z.writestr(info, f.read())
    with open(os.path.join(ROOT, "LiveSubs.exe"), "rb") as f, open(os.path.join(out, "LiveSubs.exe"), "wb") as g:
        g.write(f.read())
    info = {"version": version, "zip": entry(zpath), "exe": entry(os.path.join(out, "LiveSubs.exe"))}
    with open(os.path.join(out, "update.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


def login(sha):
    """The GitHub name of whoever made the commit, for the notes; '' if GitHub doesn't say."""
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        return ""
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/commits/{sha}",
                                 headers={"Authorization": f"Bearer {token}", "User-Agent": "LiveSubs-release",
                                          "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return (json.load(r).get("author") or {}).get("login") or ""
    except Exception:
        return ""


def notes(version, out):
    groups = {"feat": ("✨ New Features", []), "fix": ("🐛 Bug Fixes", [])}
    for sha, kind, text, _ in commits_since(last_tag()):
        group = groups.get(kind.rstrip("!"))
        if group:
            who = login(sha)
            by = f" *(commit by @{who})*" if who else ""
            group[1].append(f"- [`{sha[:7]}`](https://github.com/{REPO}/commit/{sha}) - {text}{by}")
    lines = [f"![Release downloads](https://img.shields.io/github/downloads/{REPO}/v{version}/total)", ""]
    for title, items in groups.values():
        if items:
            lines += [f"### {title}", *items, ""]
    lines += ["### Install or update",
              "- **New here?** Download **LiveSubs.exe** below and run it. It sets everything up.",
              "- **Already have LiveSubs?** It updates by itself the next time it opens.", ""]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "notes.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "next":
        print(next_version())
    elif what == "stamp":
        stamp(sys.argv[2])
    elif what == "files":
        files(sys.argv[2], sys.argv[3])
    elif what == "notes":
        notes(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
