#!/bin/zsh
set -eu
cd "${0:A:h}"
bundle="$PWD/StemFix.component"
dest="$HOME/Library/Audio/Plug-Ins/Components"
target="$dest/StemFix.component"
if [[ ! -d "$bundle" ]]; then
    print "Keep this installer next to StemFix.component."
    exit 1
fi
/usr/bin/codesign --verify --strict "$bundle"
/bin/mkdir -p "$dest"
if [[ -e "$target" || -L "$target" ]]; then
    if ! /usr/bin/diff -qr "$bundle" "$target" >/dev/null; then
        print "A different version is installed. Move it out of Components first. Nothing was replaced."
        exit 1
    fi
else
    stage=$(/usr/bin/mktemp -d "$dest/.stemfix.XXXXXX")
    /usr/bin/ditto "$bundle" "$stage/StemFix.component"
    /usr/bin/codesign --verify --strict "$stage/StemFix.component"
    /bin/mv -n "$stage/StemFix.component" "$target"
    /bin/rmdir "$stage"
fi
print "Installed $target"
print "Waiting for Audio Unit registration…"
for n in {1..20}; do
    if /usr/bin/auval -s aufx 2>&1 | /usr/bin/grep -q 'StFx.*SeDr'; then break; fi
    /bin/sleep 1
done
log=$(/usr/bin/mktemp "$PWD/Validation.XXXXXX")
print "Validation log: $log"
set -o pipefail
if /usr/bin/auval -v aufx StFx SeDr 2>&1 | /usr/bin/tee "$log"; then
    print "Open Logic and select Audio FX > Audio Units > Session Drummer > Stem Fix on a stereo track."
else
    print "Validation did not complete successfully. Keep the log for diagnosis. StemFix.app can still export WAV files."
    exit 1
fi
