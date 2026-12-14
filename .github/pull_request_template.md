## Summary

Describe the user-visible outcome and architectural changes in this pull request.

## Verification

- [ ] `python -m pytest`
- [ ] `python -m pre_commit run --all-files`
- [ ] GUI lint, tests, and build (`make gui-check`) when `gui/` changed
- [ ] Packaging smoke & environment check (`python scripts/ci_check.py --full`) when schemas, packaging, or CI changed

## Safety & Hygiene

- [ ] No secrets, personal filesystem paths, model weights, audio, proprietary game archives, or `.feedpak` binaries committed
- [ ] Documentation updated if CLI flags, APIs, or configuration changed
