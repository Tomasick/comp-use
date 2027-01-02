#!/usr/bin/env bash
set -euo pipefail

EXPECTED_BASE="65ab75e"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="$SCRIPT_DIR/patches"

CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=1
  shift
fi

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 [--check] <path-to-basalt-repo>" >&2
  exit 2
fi

TARGET="$1"
if [[ ! -d "$TARGET" || ! -f "$TARGET/CMakeLists.txt" || ! -d "$TARGET/src" ]]; then
  echo "[basalt-patch] Error: '$TARGET' does not look like a Basalt source tree (missing CMakeLists.txt or src/)." >&2
  exit 2
fi

if [[ -d "$TARGET/.git" ]] && command -v git >/dev/null 2>&1; then
  HEAD_REV="$(git -C "$TARGET" rev-parse --short HEAD 2>/dev/null || true)"
  if [[ -n "$HEAD_REV" && "$HEAD_REV" != "$EXPECTED_BASE" ]]; then
    echo "[basalt-patch] Warning: target HEAD is $HEAD_REV (patches were generated against $EXPECTED_BASE)." >&2
    echo "[basalt-patch] Continuing with compatibility check..." >&2
  fi
fi

shopt -s nullglob
PATCHES=("$PATCH_DIR"/00*.patch)
shopt -u nullglob

if [[ ${#PATCHES[@]} -eq 0 ]]; then
  echo "[basalt-patch] Error: no patches found in $PATCH_DIR" >&2
  exit 1
fi

# Verify sequential compatibility in a scratch sandbox so a conflict never
# leaves the target Basalt tree half-patched.
SANDBOX="$(mktemp -d)"
trap 'rm -rf "$SANDBOX"' EXIT

TOUCHED_FILES="$(
  for p in "${PATCHES[@]}"; do
    awk '/^\+\+\+ b\// { sub(/^\+\+\+ b\//, ""); print }' "$p"
  done | sort -u
)"

while IFS= read -r rel_file; do
  [[ -z "$rel_file" ]] && continue
  if [[ -f "$TARGET/$rel_file" ]]; then
    mkdir -p "$SANDBOX/$(dirname "$rel_file")"
    cp "$TARGET/$rel_file" "$SANDBOX/$rel_file"
  fi
done <<< "$TOUCHED_FILES"

echo "[basalt-patch] Checking ${#PATCHES[@]} patches sequentially against $TARGET..."
for p in "${PATCHES[@]}"; do
  if ! (cd "$SANDBOX" && git apply "$p"); then
    echo "[basalt-patch] Error: patch failed to apply cleanly: $(basename "$p")" >&2
    exit 1
  fi
done

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "[basalt-patch] OK: all ${#PATCHES[@]} patches apply cleanly."
  exit 0
fi

echo "[basalt-patch] Applying ${#PATCHES[@]} patches to $TARGET..."
for p in "${PATCHES[@]}"; do
  (cd "$TARGET" && git apply "$p")
  echo "  applied $(basename "$p")"
done

echo "[basalt-patch] Done. Rebuild Basalt with CMake/CUDA, e.g.:"
echo "  cd \"$TARGET\" && cmake --build build -j"
