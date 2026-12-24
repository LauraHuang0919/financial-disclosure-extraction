# Financial Disclosure Extraction and Evaluation

**Ruoran (Laura) Huang · Statistics PhD student, Texas A&M University**

[Read the one-page project brief](Project-Brief.pdf) · [View synthetic inputs and labels](examples/synthetic_cases.json) · [Inspect replay output](examples/replay-output.json)

A Python project that extracts evidence of portfolio decisions from mutual fund shareholder commentary. Each record links an external event, the fund team's expectation, and a completed portfolio action to verbatim source spans. The project takes plain-text commentary as input. For filing context, see [SEC Form N-CSR](https://www.sec.gov/submit-filings/forms-index/formn-csr).

## Research results on real filings

In a research collaboration, we preprocessed **1,000 mutual fund disclosures from 2016**, reducing total word count by **about 90%**. Reviewing the archived extraction outputs, we counted **380 structured records across 33 topics**. Each record connects a market event, a fund expectation, and a portfolio action.

These figures measure the reduction in text volume and the number of records the pipeline retained. The offline demo below evaluates pipeline behavior on synthetic cases with known answers.

## Try the demo

From the repository root, run with Python 3.9 or newer:

```sh
python3 -m disclosure_extraction demo --summary
python3 -m disclosure_extraction demo
```

The demo runs offline with the standard library. The full output includes accepted records, character offsets, and reasons for rejected candidates. Offsets are zero-based and end-exclusive in the decoded source text.

In one synthetic example, the fund reports a policy rate increase, expects borrowing costs to stay high, and says it sold longer-maturity bonds in response. The output points to the exact text supporting each part of that record.

## How it works

1. **Propose candidates.** Read adjacent paragraphs together and extract a continuous excerpt with separate event, expectation, and action quotes.
2. **Verify the evidence.** Check the quotes against the source, reject missing or overlapping spans, and remove duplicates that point to the same evidence.
3. **Review the decision.** Check who took the action, whether it occurred, and whether the text connects it to the event and outlook.

The synthetic examples include a conditional trade, an action by another fund, and unrelated details that appear in adjacent paragraphs. They also include a valid decision supported across a paragraph break. Exact quotation helps with auditing. The second pass addresses questions about meaning and can still make mistakes.

## Run on your own text

Install the optional OpenAI Python client and set `OPENAI_API_KEY` in your shell. Use a Responses API model that supports structured output. Supply a UTF-8 text file containing narrative paragraphs you are authorized to send to the provider.

```sh
python3 -m pip install openai
python3 -m disclosure_extraction extract commentary.txt --model YOUR_MODEL > results.json
```

The live command sends the supplied text to the configured model for candidate extraction and review. Its output includes source excerpts. Review accepted records against the full filing before using them for analysis.

## Offline replay evaluation

The offline replay uses hand-authored candidate and review responses for six fictional documents containing two labeled decisions. It scores exact event, expectation, and action triples within each document.

| Pipeline stage | True positives | False positives | False negatives |
| --- | ---: | ---: | ---: |
| After checking source spans and removing duplicates | 2 | 3 | 0 |
| After replaying the semantic review | 2 | 0 | 0 |

These counts show how the pipeline handled known fixture cases. The real-filing run did not have exhaustive human labels, so it does not provide end-to-end precision or recall estimates.

```sh
python3 -m unittest discover -s tests -v
```

## Project materials

This portfolio demo grew out of a finance research collaboration. The repository contains a standalone Python implementation, the extraction and review prompts, fictional inputs and labels, replay output, unit tests, and an original project brief. The replay runs on fixed responses, and every published example is synthetic.
