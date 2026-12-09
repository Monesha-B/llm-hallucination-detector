# Contributing

Thank you for your interest in improving the LLM Hallucination Detector. Contributions from students, researchers and developers are welcome.

## Getting started

Fork this repository, clone your fork and create a branch for your change. Python 3.11 is used in CI.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m streamlit run app.py
```

Use the built-in fictional sample and offline mode to get familiar with the application. No API key is required for the tests.

## Ways to contribute

- Improve evidence retrieval and claim extraction.
- Add reproducible test cases for numeric mismatches, negation and paraphrases.
- Improve accessibility, documentation and error handling.
- Propose evaluation datasets or model-provider integrations.
- Report incorrect assessments with a minimal, reproducible example.

For larger changes, open an issue first to discuss the approach.

## Pull requests

1. Create a focused branch and keep unrelated changes separate.
2. Add or update tests for changed behavior.
3. Run `python -m pytest -q` and `python -m compileall -q app.py hallucination_detector`.
4. Update the README when behavior, setup or limitations change.
5. Open a pull request describing the problem, solution, tests and any remaining limitations.

Use fictional, synthetic or appropriately licensed data. Never include API keys, credentials, personal information or confidential source documents in issues, commits or pull requests. Mock external API calls in automated tests. Report suspected credential exposure privately rather than posting secrets in a public issue.

Please be respectful and constructive in discussions. By submitting a contribution, you agree to license it under the project's [MIT License](LICENSE) and confirm that you have the right to submit it.
