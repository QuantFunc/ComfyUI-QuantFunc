# Security Policy

We take the security of QuantFunc and its users seriously. Because QuantFunc ships a
closed-source native engine that runs on your machine, we hold ourselves to a clear,
public security process. This document explains how to report a vulnerability and what
to expect in return.

> **Companion document:** [`docs/NETWORK.md`](docs/NETWORK.md) enumerates the exact
> offline-first network policy (100% offline for official `INT8 ConvRot`, `A8W4 ConvRot`,
> and `NVFP4` models; one-time metadata download cached locally on first load of QuantFunc
> INT4 models; zero telemetry or heartbeats).

## Reporting a vulnerability

Please report security issues **privately** — do **not** open a public GitHub issue for a
suspected vulnerability.

- **Email:** `quantfunc@myndeer.net`

When reporting, please include:

- A description of the issue and its security impact.
- Steps to reproduce (proof-of-concept, affected version, OS/GPU, plugin + engine version).
- Any logs, crash traces, or packet captures relevant to the finding.
- Whether you intend to disclose publicly, and on what timeline.

If you wish to encrypt your report, request our PGP key in an initial (unencrypted) email
with no sensitive details.

## Our commitment (response SLA)

- **Acknowledgement:** within **3 business days** of your report.
- **Triage & initial assessment:** within **7 business days** (severity, scope, reproduction).
- **Status updates:** at least every **14 days** while the issue is open.
- **Remediation target:** a fix or mitigation for confirmed High/Critical issues within
  **90 days**; lower-severity issues on a best-effort schedule.
- **Coordinated disclosure:** we will agree a disclosure date with you and credit you (if you
  wish) in the release notes / a published advisory. We aim to publish an advisory once a fix
  is available.

## Scope

**In scope** (we want to hear about these):

- The plugin Python/JS wrapper in this repository (node layer, format adapters, the
  **engine installer and update check** in `qf_engine.py`, model loaders, web assets).
- The engine's **network / authentication / first-load metadata** path and the **engine
  download + SHA-256 verify-before-replace** flow (authenticity, integrity, signature handling).
- Credential handling and model integrity verification.
- Memory-safety or injection issues at the plugin ↔ engine boundary and at
  any path/file handling (e.g. zip-slip, path traversal).
- Any behavior that contradicts the network/privacy guarantees in `docs/NETWORK.md`.

**Out of scope / please note:**

- The closed CUDA/quantization kernels are proprietary; you may report crashes, memory-safety,
  or correctness issues you observe, but we are not obligated to disclose engine internals.
- Vulnerabilities in third-party dependencies should also be reported upstream; we will track
  and patch our usage.
- Findings requiring a already-compromised host, physical access, or social engineering of the
  user are generally out of scope.

## Safe harbor

We consider security research conducted in **good faith** and in accordance with this policy to
be authorized. We will not pursue or support legal action against researchers who:

- make a good-faith effort to avoid privacy violations, data destruction, and service disruption;
- only interact with accounts/devices they own or have explicit permission to test;
- give us a reasonable time to remediate before any public disclosure;
- do not exploit a finding beyond what is necessary to demonstrate it.

If in doubt about whether your testing is in scope, contact us at the address above before
proceeding and we will work with you.

---

*Published by **MYNDEER LLC** — see [Terms of Service](https://www.quantfunc.com/terms), [Privacy Policy](https://www.quantfunc.com/privacy), and [`docs/NETWORK.md`](docs/NETWORK.md).*
