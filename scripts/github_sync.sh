#!/usr/bin/env bash
# GitHub sync helper for Jarvis.
# Usage:
#   github_sync.sh status   - show sync status (read-only)
#   github_sync.sh push     - push current branch to origin main (safe fast-forward)
set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR" || exit 1

LOG_FILE="$REPO_DIR/.git/github_sync.log"
STATUS_FILE="$REPO_DIR/.git/github_sync_status.txt"

current_branch() {
    git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown"
}

sync_status() {
    local branch local_sha remote_sha ahead behind dirty
    branch="$(current_branch)"
    local_sha="$(git rev-parse --short HEAD 2>/dev/null || echo '?')"
    remote_sha="$(git rev-parse --short origin/main 2>/dev/null || echo '?')"
    dirty="$(git status --porcelain 2>/dev/null | wc -l)"

    # Ensure remote refs are fresh (best effort, ignore network errors)
    git fetch origin main --quiet 2>/dev/null || true
    remote_sha="$(git rev-parse --short origin/main 2>/dev/null || echo '?')"

    ahead="$(git rev-list --count origin/main..HEAD 2>/dev/null || echo '?')"
    behind="$(git rev-list --count HEAD..origin/main 2>/dev/null || echo '?')"

    echo "GitHub Sync Status"
    echo "  Branch:         $branch"
    echo "  Local HEAD:     $local_sha"
    echo "  origin/main:    $remote_sha"
    echo "  Ahead (to push): $ahead"
    echo "  Behind (to pull): $behind"
    echo "  Uncommitted:    $dirty file(s)"

    if [ "$behind" != "0" ] && [ "$behind" != "?" ]; then
        echo "  ⚠ Remote has commits not local - manual review recommended"
    fi
    if [ "$dirty" != "0" ] && [ "$dirty" != "?" ]; then
        echo "  ⚠ Uncommitted changes present (not auto-committed)"
    fi

    # Save status snapshot
    {
        echo "timestamp=$(date -Iseconds)"
        echo "branch=$branch"
        echo "local=$local_sha"
        echo "remote=$remote_sha"
        echo "ahead=$ahead"
        echo "behind=$behind"
        echo "dirty=$dirty"
    } > "$STATUS_FILE" 2>/dev/null || true
}

push_sync() {
    local branch behind
    branch="$(current_branch)"

    # 1. Determine branch
    if [ -z "$branch" ] || [ "$branch" = "HEAD" ]; then
        echo "push: detached HEAD - skipped"
        return 0
    fi

    # 2. Fetch remote to check divergence (never force)
    if ! git fetch origin main --quiet 2>/dev/null; then
        echo "push: remote unreachable - local commit safe, will retry later"
        return 0
    fi

    behind="$(git rev-list --count HEAD..origin/main 2>/dev/null || echo '0')"
    if [ "$behind" != "0" ]; then
        echo "push: remote has $behind new commit(s); auto-push stopped (manual merge needed)"
        return 0
    fi

    # 3. Push (no force) - safe fast-forward
    if git push origin "HEAD:main" 2>/dev/null; then
        echo "push: $(git rev-parse --short HEAD) pushed to origin/main"
    else
        echo "push: failed (local commit preserved)"
    fi

    # 4. Log result
    {
        echo "timestamp=$(date -Iseconds)"
        echo "branch=$branch"
        echo "head=$(git rev-parse --short HEAD)"
        echo "result=$(git log --oneline -1 2>/dev/null)"
    } >> "$LOG_FILE" 2>/dev/null || true
}

case "${1:-status}" in
    status)
        sync_status
        ;;
    push)
        push_sync
        ;;
    *)
        echo "Usage: $0 {status|push}"
        exit 1
        ;;
esac