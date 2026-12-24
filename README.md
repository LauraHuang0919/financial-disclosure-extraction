# Financial Disclosure Extraction

**Ruoran (Laura) Huang · Statistics PhD student, Texas A&M University**

[View the one-page project brief](Project-Brief.pdf)

I built a Python pipeline to extract what a mutual fund did and why from shareholder commentary. It links a market event, the fund's expectation, and a completed portfolio action to the original text.

An LLM proposes structured records, and Python checks that each quoted span appears in the input. A second review checks whether the fund actually took the action and whether the commentary connects it to the event and outlook. This catches errors that a quote match alone can miss.

## Validation

I replayed fixed candidate and review responses on six fictional disclosures with two labeled decisions. Source-span verification and deduplication left two correct records and three false positives. The replayed review removed all three false positives and retained the two correct records. These results describe the offline fixtures. Live model accuracy on real filings remains unmeasured.
