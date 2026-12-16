#!/bin/sh
# Installs local git hooks that block a commit with a provenance or hygiene hit.
set -e
root=$(git rev-parse --show-toplevel)
py="$root/.venv/bin/python"
[ -x "$py" ] || py=python3
cat > "$root/.git/hooks/pre-commit" <<HOOK
#!/bin/sh
exec "$py" "$root/scripts/check_provenance.py" --staged
HOOK
cat > "$root/.git/hooks/commit-msg" <<HOOK
#!/bin/sh
exec "$py" "$root/scripts/check_provenance.py" --msg "\$1"
HOOK
chmod +x "$root/.git/hooks/pre-commit" "$root/.git/hooks/commit-msg"
echo "hooks installed: pre-commit, commit-msg"
