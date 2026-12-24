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
if [[ -L "$target" ]]; then
    print "Refusing to replace a symbolic link."
    exit 1
fi
backup=""
if [[ ! -e "$target" ]] || ! /usr/bin/diff -qr "$bundle" "$target" >/dev/null; then
    if [[ -e "$target" ]]; then
        info="$target/Contents/Info.plist"
        /usr/bin/codesign --verify --strict "$target"
        version=$(/usr/bin/plutil -extract CFBundleShortVersionString raw "$info")
        if [[ $(/usr/bin/plutil -extract CFBundleIdentifier raw "$info") != local.sessiondrummer.StemFix ||
              ( "$version" != 0.1.0 && "$version" != 0.2.0 && "$version" != 0.3.0 && "$version" != 0.4.0 ) ]]; then
            print "Unknown build. Move it out of Components first."
            exit 1
        fi
        backup=$(/usr/bin/mktemp -d "$PWD/Backup.XXXXXX")
    fi
    stage=$(/usr/bin/mktemp -d "$dest/.stemfix.XXXXXX")
    /usr/bin/ditto "$bundle" "$stage/StemFix.component"
    /usr/bin/codesign --verify --strict "$stage/StemFix.component"
    if [[ -n "$backup" ]]; then
        /bin/mv "$target" "$backup/"
        print "Previous version saved in $backup"
    fi
    if ! /bin/mv -n "$stage/StemFix.component" "$target" || [[ -e "$stage/StemFix.component" ]]; then
        if [[ -n "$backup" && ! -e "$target" ]]; then
            /bin/mv "$backup/StemFix.component" "$target"
        fi
        print "Installation failed."
        exit 1
    fi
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
