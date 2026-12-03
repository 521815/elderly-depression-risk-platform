#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
APP_NAME="老年抑郁风险筛查桌面版"
APP_PATH="$HOME/Applications/${APP_NAME}.app"
DESKTOP_LINK="$HOME/Desktop/${APP_NAME}.app"
BUILD_DIR="${TMPDIR:-/tmp}/elderly_desktop_build"

rm -rf "$BUILD_DIR"
mkdir -p \
  "$BUILD_DIR/Contents/MacOS" \
  "$BUILD_DIR/Contents/Resources" \
  "$HOME/Applications"

clang -O2 -Wall -Wextra -o "$BUILD_DIR/Contents/MacOS/launcher" \
  "$ROOT/scripts/native_app/launcher.c"

cp "$ROOT/scripts/native_app/Info.plist" "$BUILD_DIR/Contents/Info.plist"
cp "$ROOT/output/AppIcon.icns" "$BUILD_DIR/Contents/Resources/AppIcon.icns"

rm -rf "$APP_PATH"
ditto "$BUILD_DIR" "$APP_PATH"
xattr -cr "$APP_PATH"

codesign --force --deep --sign - "$APP_PATH"
codesign --verify --verbose=2 "$APP_PATH"

if [ -e "$DESKTOP_LINK" ] && [ ! -L "$DESKTOP_LINK" ]; then
  DESKTOP_BACKUP="$HOME/Applications/${APP_NAME}.desktop-bundle-backup.app"
  rm -rf "$DESKTOP_BACKUP"
  mv "$DESKTOP_LINK" "$DESKTOP_BACKUP"
fi
ln -sfn "$APP_PATH" "$DESKTOP_LINK"

echo "Built $APP_PATH"
echo "Desktop entry: $DESKTOP_LINK"
