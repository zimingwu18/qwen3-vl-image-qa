# GitHub publishing checklist

- Repository name — `qwen3-vl-image-qa`
- About — Qwen3-VL Image QA: visual evidence grounding with LoRA post-training, cross-source evaluation, and adaptive cropping.
- Topics — `qwen3-vl`, `vision-language-model`, `visual-grounding`, `lora`, `post-training`, `vllm`, `inference-optimization`, `benchmarking`, `reproducibility`
- Suggested release title — `v0.1.1 · Qwen3-VL Image QA: Evidence Localization and Adaptive Cropping`
- [Release notes draft](release-v0.1.1.md) · [Exact source inventory](release-files.txt)

## Candidate validation

Build the candidate with `python -m scripts.release_bundle --zip output/release/qwen3-vl-image-qa-v0.1.1.zip` in an environment with the base dependencies installed. The ZIP is built from the explicit inventory. Unpack it in a new directory and run the quick-start commands. Use the source inventory as the publishing tree so local archives and previous repository history stay outside the first public release.

## After explicit authorization

1. Confirm the GitHub owner and destination. Create the repository and push the audited source tree with a first public commit. Configure About and Topics.
2. Confirm both OS jobs in `CPU CI` pass on the intended default branch. Then add a workflow badge with the actual branch and workflow URL. The MIT link in both READMEs already points to the shipped license. Add the Release badge after its target exists.
3. Publish the `v0.1.1` release and upload the checked ZIP. Use the draft text as the release body. Keep the release tag, commit and artifact inventory aligned.
4. As an anonymous visitor verify the two READMEs, embedded figures and PDF, the Release and its source archives, the CI run, and the files on the tagged tree against the manifest.
