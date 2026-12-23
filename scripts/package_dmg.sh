#!/usr/bin/env bash
# Build and package Strata-Metal.app inside a compressed macOS arm64 .dmg installer.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VERSION="${1:-v0.1.0}"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-q4-metal}"
VISION_BIN="${VISION_BIN:-$REPO_ROOT/build-vision/bin/strata-vision}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/dist}"

# Clean numeric semver for Info.plist CFBundleShortVersionString (e.g. v0.3.20-metal.1 -> 0.3.20)
CLEAN_VER="${VERSION#v}"
SHORT_VER="$(printf '%s' "$CLEAN_VER" | sed -E 's/^([0-9]+\.[0-9]+\.[0-9]+).*/\1/')"
[[ "$SHORT_VER" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || SHORT_VER="0.1.0"

[[ -x "$BUILD_DIR/strata" ]] || { echo "ERROR: missing $BUILD_DIR/strata (build it first)" >&2; exit 1; }

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/strata-metal-dmg.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

APP_NAME="Strata-Metal.app"
APP_DIR="$WORK_DIR/dmg-stage/$APP_NAME"
RES_DIR="$APP_DIR/Contents/Resources"
SM_DIR="$RES_DIR/strata-metal"
ICONSET_DIR="$WORK_DIR/AppIcon.iconset"

mkdir -p "$APP_DIR/Contents/MacOS" \
         "$SM_DIR/bin/metal/kernels" \
         "$SM_DIR/bin/metal/engine-msl" \
         "$SM_DIR/ui/static" \
         "$SM_DIR/scripts"

echo "[package-dmg] Compiling native WKWebView launcher (arm64 macOS 14+)..."
swiftc -O -target arm64-apple-macosx14.0 \
  "$REPO_ROOT/macos/StrataMetalApp.swift" \
  -framework Cocoa -framework WebKit \
  -o "$APP_DIR/Contents/MacOS/Strata-Metal"

echo "[package-dmg] Generating AppIcon.icns from CoreGraphics renderer..."
swift "$REPO_ROOT/macos/render_icon.swift" "$ICONSET_DIR"
iconutil -c icns "$ICONSET_DIR" -o "$RES_DIR/AppIcon.icns"

echo "[package-dmg] Staging engine binaries, MSL kernels, UI, and presets..."
cp -p "$BUILD_DIR/strata" "$SM_DIR/bin/strata"
if [[ -x "$BUILD_DIR/strata-nemochonk" ]]; then
  cp -p "$BUILD_DIR/strata-nemochonk" "$SM_DIR/bin/strata-nemochonk"
fi
if [[ -x "$BUILD_DIR/strata-muse" ]]; then
  cp -p "$BUILD_DIR/strata-muse" "$SM_DIR/bin/strata-muse"
fi
if [[ -x "$VISION_BIN" ]]; then
  cp -p "$VISION_BIN" "$SM_DIR/bin/strata-vision"
fi

cp -p "$REPO_ROOT/engine/metal/kernels/"*.metal "$SM_DIR/bin/metal/kernels/"
cp -p "$REPO_ROOT/engine/metal/src/engine/msl/"*.metal "$SM_DIR/bin/metal/engine-msl/"
cp -p "$REPO_ROOT/engine/include/strata/quant/strata-quant-common.h" "$SM_DIR/bin/metal/strata-quant-common.h"

cp -p "$REPO_ROOT/ui/strata_ui.py" "$SM_DIR/ui/"
cp -p "$REPO_ROOT/ui/static/"* "$SM_DIR/ui/static/"
cp -p "$REPO_ROOT/scripts/strata-ui" "$SM_DIR/scripts/"
chmod +x "$SM_DIR/scripts/strata-ui"
cp -R "$REPO_ROOT/presets" "$SM_DIR/presets"
if [[ -d "$REPO_ROOT/terminal/serve" ]]; then
  mkdir -p "$SM_DIR/terminal/tools"
  rsync -a \
    --exclude '__pycache__' \
    --exclude 'fixtures' \
    --exclude 'test_*' \
    --exclude 'mcp_fake_server.py' \
    --exclude '*.pyc' \
    "$REPO_ROOT/terminal/serve" "$SM_DIR/terminal/"
  for pkg in strata_control strata_cli; do
    if [[ -d "$REPO_ROOT/terminal/$pkg" ]]; then
      rsync -a \
        --exclude '__pycache__' \
        --exclude 'test_*' \
        --exclude '*.pyc' \
        "$REPO_ROOT/terminal/$pkg" "$SM_DIR/terminal/"
    fi
  done
  for pyf in "$REPO_ROOT/terminal/tools/"*.py; do
    [[ -f "$pyf" ]] || continue
    base="$(basename "$pyf")"
    [[ "$base" == test_* ]] && continue
    cp -p "$pyf" "$SM_DIR/terminal/tools/"
  done
fi
cp -p "$REPO_ROOT/LICENSE" "$REPO_ROOT/THIRD_PARTY_NOTICES.md" "$SM_DIR/"

GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
cat > "$SM_DIR/VERSION.txt" <<EOF
version=$VERSION
git_sha=$GIT_SHA
geometry=q4_lite
arch=macos-arm64-metal4
EOF
printf '%s\n' "$VERSION" > "$SM_DIR/bin/.strata-release"

# Strip any stray caches before signing
find "$SM_DIR" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "$SM_DIR" -name ".DS_Store" -delete 2>/dev/null || true

cat > "$APP_DIR/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>Strata-Metal</string>
  <key>CFBundleDisplayName</key>
  <string>Strata-Metal</string>
  <key>CFBundleIdentifier</key>
  <string>com.riccardototi.strata-metal</string>
  <key>CFBundleExecutable</key>
  <string>Strata-Metal</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${SHORT_VER}</string>
  <key>CFBundleVersion</key>
  <string>${SHORT_VER}</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSDesktopFolderUsageDescription</key>
  <string>Strata-Metal checks ~/Desktop/strata-metal/models to detect existing downloaded GGUF models.</string>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
</dict>
</plist>
EOF

echo "[package-dmg] Ad-hoc signing $APP_NAME..."
codesign --force --deep --sign - "$APP_DIR"

ln -s /Applications "$WORK_DIR/dmg-stage/Applications"

mkdir -p "$OUT_DIR"
DMG_NAME="Strata-Metal-${VERSION}-macos-arm64.dmg"
DMG_PATH="$OUT_DIR/$DMG_NAME"
SHA_PATH="$OUT_DIR/${DMG_NAME}.sha256"
rm -f "$DMG_PATH" "$SHA_PATH"

echo "[package-dmg] Creating compressed DMG ($DMG_NAME)..."
hdiutil create -volname "Strata-Metal" \
  -srcfolder "$WORK_DIR/dmg-stage" \
  -ov -format UDZO \
  "$DMG_PATH" >/dev/null

(cd "$OUT_DIR" && shasum -a 256 "$DMG_NAME" > "$(basename "$SHA_PATH")")
ls -lh "$DMG_PATH" "$SHA_PATH"
cat "$SHA_PATH"
