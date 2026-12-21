# Mismatch report

Judge: `mock-oracle (no LLM called)` · generated 2026-12-21T01:41:30+00:00

| Calls | Mismatches | Rate | Bot accuracy* | Judge accuracy* |
|---|---|---|---|---|
| 60 | 5 | 8.3% | 91.7% | 100.0% |

\* against the hand-written labels of the synthetic data set.

## Mismatches (bot vs. judge)

### 26684f1a · Cancel contract → Change contract
> I don't want to cancel everything I just want to drop the traffic module because it's too expensive.

- Bot: `cancel_contract` (score 0.81)
- Judge: `change_contract` (confidence 1.0)
- Reasoning: MOCK result for development. Run the pipeline with a real API key to get LLM output.

### b85048fa · Update bank details → Premium question
> My bank took the money twice this month for the same direct debit can you explain why my premium was collected two times.

- Bot: `update_bank_details` (score 0.77)
- Judge: `premium_question` (confidence 1.0)
- Reasoning: MOCK result for development. Run the pipeline with a real API key to get LLM output.

### 58b9fda5 · Claim status → Request documents
> Could you send me the written coverage confirmation for my case the court needs the paper by friday?

- Bot: `claim_status` (score 0.72)
- Judge: `request_documents` (confidence 1.0)
- Reasoning: MOCK result for development. Run the pipeline with a real API key to get LLM output.

### 250cfe25 · Lawyer request → Report a new claim
> My lawyer told me to call you to open the case he already filed the complaint at the labour court.

- Bot: `lawyer_request` (score 0.74)
- Judge: `report_claim` (confidence 1.0)
- Reasoning: MOCK result for development. Run the pipeline with a real API key to get LLM output.

### 9eb505b7 · Report a new claim → Check coverage
> I had a car accident last week and I just want to know whether my legal expenses insurance would pay for a lawyer.

- Bot: `report_claim` (score 0.78)
- Judge: `coverage_check` (confidence 1.0)
- Reasoning: MOCK result for development. Run the pipeline with a real API key to get LLM output.
