#!/usr/bin/env bash
# Move a project path (e.g. runs/awr_unit) to /scratch/users/$USER/cs221_runs/<same path> and leave a symlink.
# Copy -> verify (file count + bytes) -> swap in the symlink -> delete the home copy. Skips symlinks and missing paths.
# (user rule Nov 30: always place storage on scratch)
cd ~/cs221/project; S=/scratch/users/$USER/cs221_runs
for p in "$@"; do
  [ -L "$p" ] && continue; [ -d "$p" ] || continue
  dst=$S/$p; mkdir -p "$(dirname "$dst")"
  cp -a "$p" "$dst.tmp" || { echo "copy failed $p"; continue; }
  a=$(find "$p" -type f | wc -l); b=$(find "$dst.tmp" -type f | wc -l)
  sa=$(du -sb "$p" | cut -f1); sb=$(du -sb "$dst.tmp" | cut -f1)
  [ "$a" = "$b" ] && [ "$sa" = "$sb" ] || { echo "verify failed $p ($a/$b files, $sa/$sb bytes)"; rm -r "$dst.tmp"; continue; }
  mv "$dst.tmp" "$dst" && mv "$p" "$p.moving" && ln -s "$dst" "$p" && rm -r "$p.moving" && echo "moved $p -> $dst"
done
