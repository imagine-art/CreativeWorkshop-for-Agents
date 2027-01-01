# Security

## Reporting a vulnerability

**Please don't open a public issue.** Report it privately through GitHub:
[Report a vulnerability](https://github.com/imagine-art/CreativeWorkshop-for-Agents/security/advisories/new)
(repository → Security → Report a vulnerability).

Include what you found, how to reproduce it, and what an attacker could do with it. We'll confirm
we received it, keep you updated, and credit you in the advisory unless you'd rather stay anonymous.

## Running tools locally

- Only run providers and recipes you trust. A provider runs under your operating system account in a separate Python environment. It can access files available to that account. The runtime blocks network access for `network: none` with `sandbox-exec` on macOS and with a private network namespace (`unshare`) on Linux. Windows has no block, and neither do Linux systems that forbid unprivileged user namespaces, which includes the default setup of Ubuntu 24.04 and many containers. Set `CW_NETWORK_SANDBOX=require` to refuse to run such tools where the block cannot be applied. The block covers the network only: files stay accessible, and so do local services that listen on a Unix socket file.
- `CW_WORKSPACE` limits where the MCP server writes results. It can read inputs and recipe files outside that directory.
- The content store under `.cw/` keeps copies of inputs and results, including decrypted files. Protect this directory like your original files.
- The PDF encryption defaults are public examples. Supply your own passwords. CLI arguments may appear in shell history or process listings.

## What's in scope

CreativeWorkshop runs third-party tools on files people give it, so these matter most:

| Area | Examples |
|---|---|
| **Escaping the sandbox** | a provider bypassing an enforced network restriction or writing results outside its step directory |
| **Malicious input files** | a crafted image, video, PDF or font that makes a provider run code, or the engine misbehave |
| **Supply chain** | an unpinned or tampered dependency, model weights that execute code (we only accept safetensors/ONNX) |
| **Recipes and manifests** | a recipe or `machine.yaml` that makes the engine read or write outside the project |

Vulnerabilities in an upstream tool itself (FFmpeg, Pillow …) should also be reported to that
project. Tell us too, so we can pin a fixed version.

## Supported versions

Until the first stable release, only the latest commit on `main` receives security fixes.
