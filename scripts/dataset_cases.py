"""Hand-written test calls for the fictional insurer "Acme Legal Protection".

60 calls = 12 intents x 5 calls. In 5 of them the bot's NLU picked the wrong intent because a
surface keyword ("cancel", "lawyer", "direct debit", "case", "accident") pointed the wrong way.
Those are the calls an LLM judge that reads the whole sentence should catch.

Fields:
  key       stable id of the case
  expected  the correct intent (human label, used only to evaluate the judge)
  turns     what the caller said, as an ASR transcript (lowercase, fillers, noise tags are intended)
  bot       intent the bot's NLU found for the last turn
  score     the NLU's confidence for that decision
  first_score  optional: 2-turn calls, NLU confidence of the first (too vague) turn
"""

CASES: list[dict] = [
    # ---------------------------------------------------------------- report_claim
    dict(key="RC1", expected="report_claim", bot="report_claim", score=0.91,
         turns=["hi um I want to report a new case my landlord is refusing to give back my deposit and I need legal help"]),
    dict(key="RC2", expected="report_claim", bot="report_claim", score=0.88,
         turns=["uh I would like to open a claim my employer fired me last week and I want to challenge it"]),
    dict(key="RC3", expected="report_claim", bot="report_claim", score=0.86, first_score=0.42,
         turns=["I need to report something",
                "yes a dispute with a contractor who never finished my bathroom [inaudible] I want to file it with you"]),
    dict(key="RC4", expected="report_claim", bot="report_claim", score=0.83,
         turns=["a neighbour keeps flooding my garden I I would like to register this dispute as a new case my policy number is LP-482913"]),
    dict(key="RC5", expected="report_claim", bot="lawyer_request", score=0.74,   # MISMATCH
         turns=["my lawyer told me to call you to open the case he already filed the complaint at the labour court"]),

    # ---------------------------------------------------------------- coverage_check
    dict(key="CC1", expected="coverage_check", bot="coverage_check", score=0.90,
         turns=["before I do anything is a tenancy dispute covered under my policy"]),
    dict(key="CC2", expected="coverage_check", bot="coverage_check", score=0.85,
         turns=["would my legal protection cover me if I get sued by a cyclist"]),
    dict(key="CC3", expected="coverage_check", bot="coverage_check", score=0.87,
         turns=["does my contract include criminal law protection or only civil cases"]),
    dict(key="CC4", expected="coverage_check", bot="coverage_check", score=0.80,
         turns=["I'm thinking about suing my old employer am I insured for that I don't want to start and then hear you won't pay"]),
    dict(key="CC5", expected="coverage_check", bot="report_claim", score=0.78,   # MISMATCH
         turns=["I had a car accident last week and I just want to know whether my legal expenses insurance would pay for a lawyer"]),
         
    # ---------------------------------------------------------------- claim_status
    dict(key="CS1", expected="claim_status", bot="claim_status", score=0.90,
         turns=["I want to know what's happening with my case I sent the documents two weeks ago"]),
    dict(key="CS2", expected="claim_status", bot="claim_status", score=0.92,
         turns=["um what is the status of my claim number C-204471"]),
    dict(key="CS3", expected="claim_status", bot="claim_status", score=0.81,
         turns=["has anyone looked at my file yet nobody called me back"]),
    dict(key="CS4", expected="claim_status", bot="claim_status", score=0.84, first_score=0.45,
         turns=["I'm calling about my case",
                "yes the one about the rental dispute has the lawyer been approved yet and where are we"]),
    dict(key="CS5", expected="claim_status", bot="claim_status", score=0.89,
         turns=["my claim was filed in March and I still haven't heard anything what's the progress"]),

    # ---------------------------------------------------------------- cancel_contract
    dict(key="CN1", expected="cancel_contract", bot="cancel_contract", score=0.93,
         turns=["I want to cancel my legal protection insurance at the end of the year"]),
    dict(key="CN2", expected="cancel_contract", bot="cancel_contract", score=0.90,
         turns=["please terminate my policy I found a cheaper provider"]),
    dict(key="CN3", expected="cancel_contract", bot="cancel_contract", score=0.86,
         turns=["um how do I quit the contract and what's the notice period"]),
    dict(key="CN4", expected="cancel_contract", bot="cancel_contract", score=0.79,
         turns=["I'd like to end my contract with you I'm moving abroad next month"]),
    dict(key="CN5", expected="cancel_contract", bot="cancel_contract", score=0.80,
         turns=["I want to withdraw from the contract I signed last week I changed my mind"]),

    # ---------------------------------------------------------------- change_contract
    dict(key="CH1", expected="change_contract", bot="change_contract", score=0.90,
         turns=["I want to add the traffic module to my policy"]),
    dict(key="CH2", expected="change_contract", bot="change_contract", score=0.88,
         turns=["can I switch to the comfort tariff starting next month"]),
    dict(key="CH3", expected="change_contract", bot="change_contract", score=0.84,
         turns=["I got married and I'd like to include my husband in the contract"]),
    dict(key="CH4", expected="change_contract", bot="change_contract", score=0.82,
         turns=["uh I'd like to raise my coverage amount from fifty thousand to one hundred and fifty thousand euros"]),
    dict(key="CH5", expected="change_contract", bot="cancel_contract", score=0.81,   # MISMATCH
         turns=["I don't want to cancel everything I just want to drop the traffic module because it's too expensive"]),

    # ---------------------------------------------------------------- update_personal_data
    dict(key="PD1", expected="update_personal_data", bot="update_personal_data", score=0.94,
         turns=["I moved to a new apartment and need to change my address"]),
    dict(key="PD2", expected="update_personal_data", bot="update_personal_data", score=0.90,
         turns=["my phone number has changed please update it to 0176 555 0142"]),
    dict(key="PD3", expected="update_personal_data", bot="update_personal_data", score=0.87,
         turns=["I need to update my email address I get no mails from you anymore"]),
    dict(key="PD4", expected="update_personal_data", bot="update_personal_data", score=0.85,
         turns=["my last name changed after the wedding please correct it in your system"]),
    dict(key="PD5", expected="update_personal_data", bot="update_personal_data", score=0.80,
         turns=["uh could you correct my date of birth it's printed wrong on the letter"]),

    # ---------------------------------------------------------------- update_bank_details
    dict(key="BD1", expected="update_bank_details", bot="update_bank_details", score=0.93,
         turns=["I opened a new bank account and want to change the direct debit to it"]),
    dict(key="BD2", expected="update_bank_details", bot="update_bank_details", score=0.89,
         turns=["please change my I-BAN the old account is closed"]),
    dict(key="BD3", expected="update_bank_details", bot="update_bank_details", score=0.86,
         turns=["my bank account is being closed so I need to give you a new one for the payments"]),
    dict(key="BD4", expected="update_bank_details", bot="update_bank_details", score=0.84,
         turns=["I want to change the account you take my payments from"]),
    dict(key="BD5", expected="update_bank_details", bot="update_bank_details", score=0.82,
         turns=["the direct debit mandate needs to be renewed for my new account"]),

    # ---------------------------------------------------------------- premium_question
    dict(key="PQ1", expected="premium_question", bot="premium_question", score=0.91,
         turns=["why did my premium go up this year"]),
    dict(key="PQ2", expected="premium_question", bot="premium_question", score=0.87,
         turns=["I got a payment reminder but I already paid last week"]),
    dict(key="PQ3", expected="premium_question", bot="premium_question", score=0.80,
         turns=["can I switch to yearly payment to get a discount"]),
    dict(key="PQ4", expected="premium_question", bot="premium_question", score=0.83,
         turns=["um how much do I pay per month in total I lost the invoice"]),
    dict(key="PQ5", expected="premium_question", bot="update_bank_details", score=0.77,   # MISMATCH
         turns=["my bank took the money twice this month for the same direct debit can you explain why my premium was collected two times"]),

    # ---------------------------------------------------------------- request_documents
    dict(key="RD1", expected="request_documents", bot="request_documents", score=0.92,
         turns=["I need a copy of my insurance policy documents"]),
    dict(key="RD2", expected="request_documents", bot="request_documents", score=0.89,
         turns=["could you send me the insurance certificate for my landlord"]),
    dict(key="RD3", expected="request_documents", bot="request_documents", score=0.90,
         turns=["I lost my contract papers please send them again"]),
    dict(key="RD4", expected="request_documents", bot="request_documents", score=0.82,
         turns=["I need a proof of insurance for my tax return a yearly statement"]),
    dict(key="RD5", expected="request_documents", bot="claim_status", score=0.72,   # MISMATCH
         turns=["could you send me the written coverage confirmation for my case the court needs the paper by friday"]),

    # ---------------------------------------------------------------- lawyer_request
    dict(key="LR1", expected="lawyer_request", bot="lawyer_request", score=0.90,
         turns=["I need a lawyer for a traffic ticket can you recommend one"]),
    dict(key="LR2", expected="lawyer_request", bot="lawyer_request", score=0.88,
         turns=["can I choose my own lawyer or do I have to take one from your list"]),
    dict(key="LR3", expected="lawyer_request", bot="lawyer_request", score=0.86,
         turns=["do you have a lawyer who specializes in tenancy law in Dortmund"]),
    dict(key="LR4", expected="lawyer_request", bot="lawyer_request", score=0.80,
         turns=["I need a lawyer urgently my hearing is on monday"]),
    dict(key="LR5", expected="lawyer_request", bot="lawyer_request", score=0.85,
         turns=["um I'm looking for an attorney who handles employment disputes can you give me names"]),

    # ---------------------------------------------------------------- deductible_question
    dict(key="DQ1", expected="deductible_question", bot="deductible_question", score=0.90,
         turns=["what's my deductible if I file a case"]),
    dict(key="DQ2", expected="deductible_question", bot="deductible_question", score=0.84,
         turns=["do I have to pay anything myself when you cover a case"]),
    dict(key="DQ3", expected="deductible_question", bot="deductible_question", score=0.80,
         turns=["is there a self participation amount in my tariff"]),
    dict(key="DQ4", expected="deductible_question", bot="deductible_question", score=0.82,
         turns=["um what part of the lawyer's fees do I have to carry myself"]),
    dict(key="DQ5", expected="deductible_question", bot="deductible_question", score=0.88,
         turns=["does the excess apply per case or per year"]),

    # ---------------------------------------------------------------- complaint_or_agent
    dict(key="CA1", expected="complaint_or_agent", bot="complaint_or_agent", score=0.95,
         turns=["I want to speak to a real person please"]),
    dict(key="CA2", expected="complaint_or_agent", bot="complaint_or_agent", score=0.90,
         turns=["this is unacceptable I've been waiting three weeks for a call back I want to make a complaint"]),
    dict(key="CA3", expected="complaint_or_agent", bot="complaint_or_agent", score=0.93,
         turns=["put me through to an agent"]),
    dict(key="CA4", expected="complaint_or_agent", bot="complaint_or_agent", score=0.88,
         turns=["I'm very unhappy with how my case was handled and I want to talk to a supervisor"]),
    dict(key="CA5", expected="complaint_or_agent", bot="complaint_or_agent", score=0.90,
         turns=["can I talk to someone it's complicated and I don't want to explain it to a machine"]),
]