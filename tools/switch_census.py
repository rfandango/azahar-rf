#!/usr/bin/env python3
"""Census of the experiment switches in src/common/trace_markers.h.

For every switch: its set and bit, when the line that declares it was committed, how many of
the given releases already carried it, and where the code asks for it. A `Legacy...` switch
keeps an old path alive beside the one that is the default; the table is what decides which of
them can go, with their old paths.

    python tools/switch_census.py [--releases SHA,SHA,...] [--tsv]

Releases are given newest last. Without --releases the last two tags reachable from HEAD are
taken, and if there are no tags that column is left out.
"""
import argparse
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADER = 'src/common/trace_markers.h'
ENV = dict(os.environ, GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='safe.directory',
           GIT_CONFIG_VALUE_0='*')
SOURCES = ('.cpp', '.h', '.kt', '.S', '.c')
DIAGNOSTIC = ('No', 'Skip', 'Dump', 'Log', 'Measure', 'Verify')


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, env=ENV, capture_output=True).stdout.decode(
        'utf-8', 'replace')


def switches():
    """(set, name, value, line number) for each enumerator, as the working copy has them"""
    found = []
    current = None
    with open(os.path.join(ROOT, HEADER), encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            start = re.match(r'enum (Experiment\d*)\b', line)
            if start:
                current = start.group(1)
                continue
            if current and line.startswith('};'):
                current = None
                continue
            if current:
                item = re.match(r'\s+([A-Z][A-Za-z0-9]+)\s*=\s*(\d+)', line)
                if item:
                    found.append((current, item.group(1), int(item.group(2)), number))
    return found


def committed():
    """name -> (commit, time) of the line that declares it in HEAD"""
    lines = git('blame', '--line-porcelain', 'HEAD', '--', HEADER).split('\n')
    result = {}
    commit, when = None, 0
    for line in lines:
        head = re.match(r'([0-9a-f]{40}) \d+ \d+', line)
        if head:
            commit = head.group(1)
        elif line.startswith('committer-time '):
            when = int(line.split()[1])
        elif line.startswith('\t'):
            item = re.match(r'\s+([A-Z][A-Za-z0-9]+)\s*=\s*\d+', line[1:])
            if item:
                result[item.group(1)] = (commit, when)
    return result


def uses(names):
    """name -> list of files that mention it, the header and its .cpp left out"""
    result = {name: [] for name in names}
    pattern = re.compile(r'\b(' + '|'.join(re.escape(n) for n in names) + r')\b')
    for folder, _, files in os.walk(os.path.join(ROOT, 'src')):
        for file in files:
            if not file.endswith(SOURCES) or file.startswith('trace_markers.'):
                continue
            path = os.path.join(folder, file)
            try:
                with open(path, encoding='utf-8', errors='replace') as f:
                    text = f.read()
            except OSError:
                continue
            for name in set(pattern.findall(text)):
                result[name].append(os.path.relpath(path, ROOT).replace(os.sep, '/'))
    return result


def kind(name):
    if name.startswith('Legacy'):
        return 'old path'
    if name.startswith(DIAGNOSTIC):
        return 'diagnostic'
    return 'other'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--releases', default='')
    parser.add_argument('--tsv', action='store_true')
    args = parser.parse_args()

    releases = [r for r in args.releases.split(',') if r]
    if not releases:
        releases = [t for t in git('tag', '--merged', 'HEAD', '--sort=creatordate').split() if t][-2:]

    found = switches()
    declared = committed()
    used = uses([name for _, name, _, _ in found])

    rows = []
    for group, name, value, _ in found:
        commit, when = declared.get(name, (None, 0))
        carried = ''
        if releases:
            if commit is None:
                carried = '0'
            else:
                # (a release tag named after its commit makes git warn of an ambiguous name:
                # its output is not wanted, only whether the commit is in the release)
                carried = str(sum(
                    subprocess.run(['git', 'merge-base', '--is-ancestor', commit, release],
                                   cwd=ROOT, env=ENV, capture_output=True).returncode == 0
                    for release in releases))
        files = sorted(set(used[name]))
        rows.append({
            'set': group,
            'bit': value.bit_length() - 1,
            'name': name,
            'kind': kind(name),
            'added': time.strftime('%Y-%m-%d', time.gmtime(when)) if commit else 'uncommitted',
            'releases': carried,
            'sites': len(used[name]),
            'files': ', '.join(os.path.basename(f) for f in files[:4]) +
                     (' ...' if len(files) > 4 else ''),
        })

    columns = ['set', 'bit', 'name', 'kind', 'added'] + (['releases'] if releases else []) + \
              ['sites', 'files']
    if args.tsv:
        print('\t'.join(columns))
        for row in rows:
            print('\t'.join(str(row[c]) for c in columns))
    else:
        print('| ' + ' | '.join(columns) + ' |')
        print('|' + '---|' * len(columns))
        for row in rows:
            print('| ' + ' | '.join(str(row[c]) for c in columns) + ' |')

    out = sys.stderr
    print(f'\n{len(rows)} switches in {len(set(r["set"] for r in rows))} sets', file=out)
    for what in ('old path', 'diagnostic', 'other'):
        print(f'  {what}: {sum(r["kind"] == what for r in rows)}', file=out)
    unused = [r['name'] for r in rows if r['sites'] == 0]
    print(f'  asked for nowhere: {len(unused)} {" ".join(unused)}', file=out)
    if releases:
        ripe = [r for r in rows if r['kind'] == 'old path' and r['releases'] == str(len(releases))]
        print(f'  old-path switches carried by all of {", ".join(releases)}: {len(ripe)}', file=out)


if __name__ == '__main__':
    main()
