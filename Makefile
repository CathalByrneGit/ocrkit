PLATFORMS := linux-amd64 linux-arm64 darwin-amd64 darwin-arm64 windows-amd64 windows-arm64
VERSION ?=
LDFLAGS := -s -w $(if $(VERSION),-X main.version=$(VERSION))
LANG_PACK ?= english
TAGS ?=

.PHONY: build embed web test dist $(PLATFORMS)

# Small binary; models download on first use into the user cache.
build:
	CGO_ENABLED=0 go build -trimpath -tags "$(TAGS)" -ldflags "$(LDFLAGS)" -o bin/ocrkit ./cmd/ocrkit

# Fully offline binary with a language pack compiled in (about +10 MB).
embed: build
	bin/ocrkit models vendor $(LANG_PACK) models/assets
	$(MAKE) build TAGS=embedmodels

# Rebuild the web UI (Svelte 5 + kit-ui) into web/static, which the binary
# embeds. The built files are committed, so `make build` needs no Node.
web:
	cd web/ui && npm ci --ignore-scripts && npm run check && npm run build

test:
	go test ./...

# Cross-compile static binaries (use `make dist TAGS=embedmodels` after `make embed` for offline builds).
dist: $(PLATFORMS)

$(PLATFORMS):
	CGO_ENABLED=0 GOOS=$(word 1,$(subst -, ,$@)) GOARCH=$(word 2,$(subst -, ,$@)) \
		go build -trimpath -tags "$(TAGS)" -ldflags "$(LDFLAGS)" -o dist/ocrkit-$@$(if $(findstring windows,$@),.exe,) ./cmd/ocrkit
