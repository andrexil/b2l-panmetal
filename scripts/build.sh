#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause
# Builds PanMetal for macOS 26 arm64e on a Mac (or a macOS GitHub runner) with the macOS SDK. Output in $O:
#   libpanmetal.dylib    the direct core (rwa_* contract, no Gallium), install name /usr/local/lib/b2l-panmetal/
#   libhakiosmetal.dylib the Objective-C Metal device layer (third_party/scion), loading libpanmetal by path
#   B2LPanMetal.bundle   Contents/{Info.plist,MacOS/B2LPanMetal}: the plug-in macOS Metal loads for the IOAccelerator
# Install on the target's macOS root: both dylibs to /usr/local/lib/b2l-panmetal/, the bundle to
# /System/Library/Extensions/.
#
#   MESA_SRC=/path/to/mesa-25.0.7 O=out bash scripts/build.sh
#
# Milestone 0 needs only Mesa's include/drm-uapi headers. Later milestones add Mesa's AIR front end, Bifrost
# compiler and panfrost hardware libraries.
#
# Compile and link are separate steps: recent Xcode drivers take -fno-ptrauth-returns/-calls when compiling and refuse
# them when linking. The flags matter: the target CPU (Exynos 9820) has no pointer authentication, so every signed
# return would be a trap the kernel emulates.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
O=${O:-$R/out}
MESA_SRC=${MESA_SRC:?path to a Mesa 25.0.7 source tree (for include/drm-uapi)}
LIBDIR=/usr/local/lib/b2l-panmetal
SDK=$(xcrun --sdk macosx --show-sdk-path)
CLANG=$(xcrun --sdk macosx -f clang)
BASE="-target arm64e-apple-macos26.0 -isysroot $SDK"
CFLAGS="$BASE -O2 ${B2L_PTRAUTH_FLAGS--fno-ptrauth-returns -fno-ptrauth-calls} -Wno-deprecated-declarations -Wno-unused"
T=$O.src
rm -rf "$O" "$T"; mkdir -p "$O/B2LPanMetal.bundle/Contents/MacOS" "$T"
cc_obj() { local out=$1; shift; "$CLANG" $CFLAGS -c -o "$out" "$@"; }
ld_img() { "$CLANG" $BASE "$@"; }

# 1. the core
cc_obj "$T/pm_core.o" -I"$R/third_party/hakios-drm" -I"$MESA_SRC/include" -I"$R/third_party/scion" "$R/src/pm_core.c"
cc_obj "$T/hakios.drm.o" -I"$R/third_party/hakios-drm" -I"$MESA_SRC/include" "$R/third_party/hakios-drm/hakios.drm.c"
ld_img -dynamiclib -install_name $LIBDIR/libpanmetal.dylib -framework IOKit -framework CoreFoundation \
	-o "$O/libpanmetal.dylib" "$T/pm_core.o" "$T/hakios.drm.o"

# 2. the device layer, pointed at the core instead of its original compiler library
for f in "$R"/third_party/scion/*.m "$R"/third_party/scion/*.h; do
	sed -e "s#/redwood/lib/libhakiosair.dylib#$LIBDIR/libpanmetal.dylib#g" -e "s#/redwood/lib/#$LIBDIR/#g" \
		"$f" > "$T/$(basename "$f")"
done
grep -q "$LIBDIR/libpanmetal.dylib" "$T/hakiosmetal_air.m"
cc_obj "$T/hakiosmetal_air.o" -I"$T" "$T/hakiosmetal_air.m"
cc_obj "$T/hakiosdrawable.o" -I"$T" "$T/hakiosdrawable.m"
ld_img -dynamiclib -install_name $LIBDIR/libhakiosmetal.dylib \
	-framework Foundation -framework IOKit -framework Metal -framework IOSurface -lobjc \
	-o "$O/libhakiosmetal.dylib" "$T/hakiosmetal_air.o" "$T/hakiosdrawable.o"

# 3. the plug-in bundle (macOS layout)
cc_obj "$T/pm_plugin.o" "$R/src/pm_plugin.m"
ld_img -bundle -framework Foundation -framework IOKit -lobjc \
	-o "$O/B2LPanMetal.bundle/Contents/MacOS/B2LPanMetal" "$T/pm_plugin.o" "$O/libhakiosmetal.dylib"
cat > "$O/B2LPanMetal.bundle/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleIdentifier</key><string>dev.b2l.panmetal</string>
	<key>CFBundleName</key><string>B2LPanMetal</string>
	<key>CFBundleExecutable</key><string>B2LPanMetal</string>
	<key>CFBundlePackageType</key><string>BNDL</string>
	<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
	<key>CFBundleVersion</key><string>1</string>
	<key>CFBundleSupportedPlatforms</key><array><string>MacOSX</string></array>
	<key>NSPrincipalClass</key><string>B2LPanMetalDevice</string>
</dict>
</plist>
PLIST

# 4. no signed returns in our objects (checked), no PAC branches in the linker's stubs, ad-hoc signatures
for f in "$T"/*.o; do
	if xcrun otool -tv "$f" | grep -qE '\bretab\b|\bpacibsp\b'; then echo "signed returns left in $f"; exit 1; fi
done
python3 "$R/scripts/unsign-branches.py" "$O"/*.dylib "$O/B2LPanMetal.bundle/Contents/MacOS/B2LPanMetal"
for f in "$O"/*.dylib "$O/B2LPanMetal.bundle/Contents/MacOS/B2LPanMetal"; do /usr/bin/codesign --force --sign - "$f"; done
/usr/bin/codesign --force --sign - "$O/B2LPanMetal.bundle"
rm -rf "$T"
for f in "$O"/*.dylib "$O/B2LPanMetal.bundle/Contents/MacOS/B2LPanMetal"; do
	echo "$(shasum -a 256 "$f" | cut -c1-16)  $(lipo -archs "$f")  $f"
done
