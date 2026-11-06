# SentinelAI

[![PyPI version](https://img.shields.io/pypi/v/nitaanth-sentinelai.svg)](https://pypi.org/project/nitaanth-sentinelai/)
[![Docker Pulls](https://img.shields.io/docker/pulls/nitaanth11/sentinelai.svg)](https://hub.docker.com/r/nitaanth11/sentinelai)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

An enterprise-grade, deterministic security scanning platform and Python library that orchestrates multiple established static analysis (SAST), secret detection, and software supply-chain (SCA) tools over a codebase. SentinelAI normalizes and correlates cross-tool findings into unified, deduplicated issues and renders reports across **SARIF 2.1.0**, **HTML**, **Markdown**, and **JSON**. 

AI enrichment is available via a multi-provider pipeline supporting **Groq (Llama 3.3-70B)**, **Google Gemini 2.5 Flash**, and **local Ollama (Llama 3.1)** with privacy egress controls, secret redaction, and closed-loop AST-validated remediation (`fix` / `undo`).

SentinelAI is shortlisted at **ICCIDC 2026 (Bali, Indonesia)**, presenting a reproducible, fail-closed framework for correlated security scanning and grounded AI remediation.

---

## What it does

Most security tools answer *"what did this individual tool find?"* SentinelAI runs up to five industry-standard tools and answers *"what is actually vulnerable in this repository?"* — deduplicating overlapping findings under different tool-specific rule IDs and grading severity consistently.

- **Runs real tools, not reimplementations:** Semgrep, Bandit, GitLeaks, and optionally Trivy and OSV-Scanner, invoked via subprocesses and parsed from their documented JSON schemas.
- **Cross-Scanner Correlation:** Correlates findings from different scanners reporting the same defect based on normalized CWE taxonomy and source code line proximity.
- **Closed-Loop AST Remediation:** Computes patch diffs, validates Python AST syntax before modifying files, and enables atomic rollback sessions.
- **Fails closed:** If a scanner is missing or errors, the scan fails with a distinct exit code rather than silently reporting fewer findings.
- **Deterministic output:** Finding IDs are content-derived, ensuring two runs of the same commit produce the identical report.

---

## Deployment & Installation

SentinelAI can be installed globally as a Python CLI/library via PyPI, run as a pre-built container via Docker Hub, or built from source.

### 1. Install via PyPI (Recommended for Python Environments)

Published on PyPI as [`nitaanth-sentinelai`](https://pypi.org/project/nitaanth-sentinelai/):

```bash
pip install nitaanth-sentinelai
```

Verify installation:
```bash
sentinelai --help
sentinelai version
```

### 2. Run via Docker Hub (Zero-Install / Universal)

The production-grade container image is pre-packaged with all 5 scanners (pinned versions, checksum-verified) and published on Docker Hub as [`nitaanth11/sentinelai:latest`](https://hub.docker.com/r/nitaanth11/sentinelai):

```bash
# Pull the image
docker pull nitaanth11/sentinelai:latest

# Run scan on any project (macOS/Linux)
docker run --rm \
  -v "$(pwd):/workspace:ro" \
  -v "$(pwd)/output:/output" \
  nitaanth11/sentinelai:latest scan /workspace --format html -o /output/report.html
```

#### Bundled Convenience Scripts:
The repository includes pre-configured wrapper scripts that automatically mount directories and read your `.env` file:
- **Windows PowerShell:** `.\sentinelai.ps1 scan sentinelai-manual-test`
- **macOS / Linux:** `./sentinelai.sh scan sentinelai-manual-test`

### 3. Install from Source

```bash
git clone https://github.com/tanayaparalkar/capstone.git
cd capstone/sentinelai-cli
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

---

## CLI Usage

### Basic Scan (Core Tier)
Runs Semgrep, Bandit, and GitLeaks:

```bash
# Scan current directory
sentinelai scan .

# Scan specific directory
sentinelai scan sentinelai-manual-test

# Generate interactive HTML report
sentinelai scan . --format html -o report.html

# Generate SARIF report for GitHub Code Scanning / IDE integration
sentinelai scan . --format sarif -o results.sarif
```

### Re-render Existing Scans (`sentinelai report`)
Re-render already-saved JSON results into any format without re-scanning:

```bash
sentinelai scan . --format json -o scan-result.json
sentinelai report scan-result.json --format html -o report.html
sentinelai report scan-result.json --format markdown
```

### Extended Tier: Dependency Scanning
`--extended` adds **Trivy** and **OSV-Scanner** for software composition analysis (SCA):

```bash
sentinelai scan . --extended
```

### Interactive AST Remediation (`sentinelai fix` & `undo`)
Review vulnerabilities, view unified diffs, validate AST syntax, and apply fixes interactively:

```bash
# Interactive step-by-step remediation
sentinelai fix sentinelai-manual-test

# Auto-apply all verified fixes
sentinelai scan sentinelai-manual-test --apply-patches

# Roll back the most recent remediation session
sentinelai undo
```

### CI/CD Security Gating
Exit with code `1` if findings at or above a given severity are detected:

```bash
sentinelai scan . --fail-on high
```

| Exit Code | Meaning |
|---|---|
| `0` | Success (no findings crossing threshold) |
| `1` | Security gate threshold crossed |
| `2` | Invalid input or conflicting flags |
| `3` | Scanner or provider failure (fails closed) |
| `4` | Internal unexpected error |

---

## AI Enrichment & Multi-Provider Architecture

SentinelAI provides grounded, multi-agent AI triage (evidence analysis, exploit analysis, critic, and remediation).

Inspect supported providers and their data-retention policies:
```bash
sentinelai providers
```

### Using Groq (Cloud LLM - Llama 3.3-70B)
Fast cloud inference with strict egress checks:
```bash
export GROQ_API_KEY="your-groq-key"          # Windows: $env:GROQ_API_KEY="your-groq-key"
sentinelai scan . --ai-provider groq --egress allow
```

### Using Local Ollama (Zero-Egress / Air-Gapped)
Completely offline, zero API keys required:
```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text

export SENTINELAI_AI_LLM_MODEL=llama3.1:8b
export SENTINELAI_AI_EMBEDDING_MODEL=nomic-embed-text

sentinelai scan . --ai
```

---

## Programmatic Python Library Usage

SentinelAI can be imported and executed programmatically inside your own Python applications, security automation pipelines, or scripts:

```python
from sentinelai.providers.live_provider import LiveFindingsProvider
from sentinelai.contracts import ScanMode, ScannerTier

# Initialize the live orchestrator
provider = LiveFindingsProvider()

# Execute scan over a repository path
result = provider.get_scan_result(
    repo_path="./my-project",
    mode=ScanMode.STANDARD,
    tier=ScannerTier.CORE
)

print(f"Total raw findings: {len(result.scanner_findings)}")
print(f"Correlated distinct issues: {len(result.correlated_findings)}")

# Inspect individual findings
for finding in result.scanner_findings:
    print(f"[{finding.scanner_name}] {finding.severity.value.upper()}: {finding.message} at {finding.location.path}:{finding.location.line_start}")
```

---

## Project Structure

```
capstone/
├── sentinelai-cli/            The CLI application & Python package
│   ├── sentinelai/            Core logic (scanners, correlation, AI, patcher, reporting)
│   ├── tests/                 Test suite (1,100+ tests)
│   ├── docs/CONTRACTS.md      Data contracts between layers
│   └── pyproject.toml         PyPI package build configuration
├── sentinelai-manual-test/    Intentionally vulnerable benchmark fixture
├── Dockerfile                 Reproducible, multi-arch container image
├── sentinelai.ps1             PowerShell CLI container wrapper
├── sentinelai.sh              macOS/Linux CLI container wrapper
├── .github/workflows/ci.yml   CI test suite & self-scanning security gate
├── PAPER_RESULTS.md           Empirical paper measurements (ICCIDC 2026)
└── POLISH_REPORT.md           Engineering hardening log
```

---

## Testing

Run the test suite across unit, contract, and integration tests:

```bash
cd sentinelai-cli
pip install -e ".[dev]"
pytest -q            # Runs default unit & integration suite (1,100+ tests)
pytest -q -m ""      # Includes live scanner benchmark tests
```

---

## License

Released under the [MIT License](LICENSE).
