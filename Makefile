CXX := xcrun clang++
FLAGS := -std=c++20 -Wall -Wextra -Werror -O2
MAC := $(FLAGS) -fobjc-arc -framework Cocoa -framework AVFoundation -framework AudioToolbox -framework UniformTypeIdentifiers
AU := build/StemFix.component
APP := build/StemFix.app
BIN := $(AU)/Contents/MacOS/StemFix
DEST := $(HOME)/Library/Audio/Plug-Ins/Components
HEADERS := Analysis.hpp Repair.hpp Interface.hpp AudioFile.hpp TrackCapture.hpp Colour.hpp

.PHONY: all test install
all: $(BIN) $(APP)/Contents/MacOS/StemFix
$(BIN): Component.mm Editor.mm Info.plist $(HEADERS) Makefile
	mkdir -p $(dir $@)
	cp Info.plist $(AU)/Contents/
	$(CXX) $(MAC) -bundle Component.mm Editor.mm -o $@
	codesign --force --sign - $(AU)
	codesign --verify --strict $(AU)
$(APP)/Contents/MacOS/StemFix: Editor.mm App.plist $(HEADERS) Makefile
	mkdir -p $(dir $@)
	cp App.plist $(APP)/Contents/Info.plist
	$(CXX) $(MAC) -DSTANDALONE Editor.mm -o $@
	codesign --force --sign - $(APP)
	codesign --verify --strict $(APP)
build/test-unit: TestUnit.mm $(HEADERS)
	mkdir -p build
	$(CXX) $(MAC) $< -o $@
build/test-editor: TestEditor.mm Editor.mm $(HEADERS)
	mkdir -p build
	$(CXX) $(MAC) $< -o $@
test: $(BIN) build/test-unit build/test-editor
	build/test-editor
	$(CXX) $(FLAGS) TestAnalysis.cpp -o build/test-analysis
	$(CXX) $(FLAGS) TestRepair.cpp -o build/test-repair
	$(CXX) $(FLAGS) TestColour.cpp -o build/test-colour
	build/test-colour
	build/test-analysis
	build/test-repair
	build/test-unit $(BIN)
	python3 -B -m unittest discover
install: test
	mkdir -p "$(DEST)"
	mkdir "$(DEST)/StemFix.component"
	cp -R $(AU)/Contents "$(DEST)/StemFix.component/"
	codesign --verify --strict "$(DEST)/StemFix.component"

.PHONY: package
package: all test
	mkdir -p build/Preview
	ditto $(APP) build/Preview/StemFix.app
	ditto $(AU) build/Preview/StemFix.component
	cp PROTOTYPE.md Install-Stem-Fix.command build/Preview/
	chmod +x build/Preview/Install-Stem-Fix.command
	ditto -c -k --keepParent build/Preview build/StemFix-0.4.1.zip

build/test-recording: TestRecording.mm $(HEADERS)
	mkdir -p build
	$(CXX) $(MAC) $< -o $@
