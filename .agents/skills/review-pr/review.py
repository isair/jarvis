"""Read-only GitHub evidence and decision checks for both review skills."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pages(fetch):
    result, seen, cursor = [], set(), None
    while True:
        page = fetch(cursor)
        result.extend(page['nodes'])
        info = page['pageInfo']
        if not info['hasNextPage']:
            return result
        cursor = info['endCursor']
        require(cursor and cursor not in seen, 'Broken pagination')
        seen.add(cursor)


def coverage(paths, count):
    return [] if len(set(paths)) == len(paths) == count and count else ['Incomplete manifest']


def missing_patches(files):
    gaps = []
    for item in files:
        patch = item.get('patch') or ''
        lines = sum(line.startswith(('+', '-')) for line in patch.split('\n'))
        if not patch or lines != item['changes']:
            gaps.append('Missing or partial patch for ' + item['filename'])
    return gaps


def decide(snapshot, report):
    require(report['evidence'] == snapshot['digest'], 'Stale evidence')
    require(report['verification'] in ('confirmed', 'missing', 'disputed'), 'Invalid verification')
    for key in ('reviewed', 'gaps', 'findings'):
        require(isinstance(report[key], list), 'Expected list')
    levels = set()
    for finding in report['findings']:
        require(finding['level'] in ('urgent', 'blocker', 'advice')
                and isinstance(finding['proof'], str) and finding['proof'].strip(),
                'Invalid finding')
        levels.add(finding['level'])
    incomplete = (snapshot['gaps'] or report['gaps'] or report['verification'] != 'confirmed'
                  or sorted(report['reviewed']) != sorted(snapshot['paths']))
    expected = ('REQUEST_CHANGES' if levels & {'urgent', 'blocker'} else
                'COMMENT' if incomplete or levels else 'APPROVE')
    require(report['verdict'] == expected, 'Inconsistent verdict, expected ' + expected)
    return expected


def run(*args):
    return subprocess.check_output(args, timeout=90, stderr=subprocess.DEVNULL).decode()


def threads(owner, repo, number):
    def query(cursor, node=None):
        fields = 'nodes{id author{login} body updatedAt} pageInfo{hasNextPage endCursor}'
        if node:
            selection = 'node(id:$id){... on PullRequestReviewThread{comments(first:50,after:$c){' + fields + '}}}'
            declaration = ',$id:ID!'
            params = ['-f', 'id=' + node]
        else:
            selection = ('repository(owner:$o,name:$r){pullRequest(number:$n){'
                         'reviewThreads(first:50,after:$c){nodes{id isResolved isOutdated path line}'
                         'pageInfo{hasNextPage endCursor}}}}')
            declaration = ',$o:String!,$r:String!,$n:Int!'
            params = ['-f', 'o=' + owner, '-f', 'r=' + repo, '-F', 'n=' + number]
        if cursor:
            params.extend(['-f', 'c=' + cursor])
        document = 'query($c:String' + declaration + '){' + selection + '}'
        data = json.loads(run('gh', 'api', 'graphql', '-f', 'query=' + document, *params))['data']
        return data['node']['comments'] if node else data['repository']['pullRequest']['reviewThreads']

    result = pages(query)
    for thread in result:
        thread['comments'] = pages(lambda cursor: query(cursor, thread['id']))
    return result


def snapshot(repo, number, prior):
    require(re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_][A-Za-z0-9_.-]*', repo)
            and re.fullmatch('[1-9][0-9]*', number), 'Invalid PR')
    root = 'repos/' + repo
    pr = root + '/pulls/' + number

    def identity():
        data = json.loads(run('gh', 'api', pr))
        require(data['state'] == 'open', 'Closed PR')
        return dict(repo=repo, number=number, title=data['title'], body=data['body'],
                    head=data['head']['sha'], base=data['base']['sha'],
                    target=data['base']['ref'], count=data['changed_files'])

    def rows(endpoint, field=None):
        batches = json.loads(run('gh', 'api', '--paginate', '--slurp', endpoint + '?per_page=100'))
        return [item for batch in batches for item in (batch[field] if field else batch)]

    data = identity()
    files = rows(pr + '/files')
    paths = [item['filename'] for item in files]
    gaps = coverage(paths, data['count']) + missing_patches(files)
    if data['target'] != 'develop':
        gaps.append('Unexpected base')
    head = data['head']
    data.update(paths=paths, files=files, gaps=gaps, reviews=rows(pr + '/reviews'),
                conversation=rows(root + '/issues/' + number + '/comments'),
                threads=threads(*repo.split('/'), number),
                checks=rows(root + '/commits/' + head + '/check-runs', 'check_runs'),
                statuses=rows(root + '/commits/' + head + '/statuses'))
    data['baseline'] = None
    data['delta'] = None
    if prior:
        require(re.fullmatch('[0-9a-f]{40}', prior), 'Invalid prior commit')
        try:
            data['delta'] = run('git', 'diff', '--no-ext-diff', '--no-textconv',
                                '--no-color', prior, head, '--')
            data['baseline'] = prior
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, UnicodeError):
            pass
    require(identity().items() <= data.items(), 'PR changed during collection')
    data['digest'] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo')
    parser.add_argument('number')
    parser.add_argument('--prior')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    data = snapshot(args.repo, args.number, args.prior)
    if args.report:
        print('🔎', decide(data, json.loads(args.report.read_text(encoding='utf-8'))))
    else:
        print(json.dumps(data))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError):
        sys.exit('⛔ Evidence or verdict check failed. Withhold approval and refresh the review.')
