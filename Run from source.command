#!/bin/zsh -l
# Double-click to start Pilgrim Autosplitter from source (current git branch).
cd "$(dirname "$0")/src" || exit 1
echo "Pilgrim Autosplitter from source - branch: $(git -C .. branch --show-current 2>/dev/null)"
python3 pilgrim_autosplitter.py
