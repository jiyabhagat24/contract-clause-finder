# Error analysis (train queries)
Auto-generated from the final configuration; read the diagnosis lines critically and refine them in REPORT.md.

## covered low precision  (4 shown)

_the answer is covered but most retrieved characters are other text: chunks are much longer than the answer_
- **b0116** `Consider the Endorsement Agreement between ABG-Shaq, LLC and Papa John's International, Inc.; Are any of the licenses granted under this contract irrevocable or`
  - gold (787 chars, cuad/PapaJohnsInternationalInc_20190617_8-K_EX-10.1_11707365_EX-10.1_Endorsement Agreement.txt @28102): PAPA JOHN'S hereby grants to ABG and CELEBRITY, a royalty-free, perpetual, irrevocable, fully- paid, assignable, transferable, sublicensable right and license to utilize the Materials, in their entirety or any portions t…
  - top hit: PAPA JOHN'S hereby grants to ABG and CELEBRITY, a royalty-free, perpetual, irrevocable, fully- paid, assignable, transferable, sublicensable right and license to utilize the Materials, in their entirety or any portions t…  (doc matches)
  - recall@10=0.54 precision@10=0.088, confidence=32.983, median chunk ≈ 503 chars
- **b0118** `Consider the Endorsement Agreement between ABG-Shaq, LLC and Papa John's International, Inc.; Is there a cap on liability under this contract?`
  - gold (638 chars, cuad/PapaJohnsInternationalInc_20190617_8-K_EX-10.1_11707365_EX-10.1_Endorsement Agreement.txt @58826): TO THE MAXIMUM EXTENT PERMISSIBLE UNDER APPLICABLE LAW, NEITHER ABG NOR AUTHENTIC BRANDS GROUP LLC NOR CELEBRITY SHALL BE LIABLE TO PAPA JOHN'S FOR ANY CONSEQUENTIAL, INCIDENTAL, PUNITIVE, EXEMPLARY, OR SPECIAL DAMAGES, …
  - top hit: Exhibit 10.1  ENDORSEMENT AGREEMENT  THIS ENDORSEMENT AGREEMENT ("Agreement") is made and entered into effective March 15, 2019 (the "Effective Date") by and among, on the one hand, ABG-Shaq, LLC, a Delaware limited liab…  (doc matches)
  - recall@10=0.61 precision@10=0.079, confidence=37.550, median chunk ≈ 503 chars
- **b0084** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Is there an anti-assignment clause in this contract?`
  - gold (335 chars, cuad/KINGPHARMACEUTICALSINC_08_09_2006-EX-10.1-PROMOTION AGREEMENT.txt @28504): Except pursuant to Section 16.9 or in connection with the use of Third Party Sales Representatives, King shall not assign, subcontract or otherwise transfer or delegate any of its rights or obligations under this Agreeme…
  - top hit: In consideration of the mutual covenants in this Assignment, and other good and valuable consideration, the Parties agree as follows: AGREEMENT 1. Assignment and Assumption. a. The Assignor hereby assigns, transfers, and…  (doc differs)
  - recall@10=0.62 precision@10=0.063, confidence=22.054, median chunk ≈ 503 chars
- **b0122** `Consider the Agency Agreement between General Electric Capital Corporation and Duckwall-Alco Stores, Inc. for Equipment Leasing; What licenses are granted under`
  - gold (542 chars, cuad/ALCOSTORESINC_12_14_2005-EX-10.26-AGENCY AGREEMENT.txt @5588): with respect to any documentation, technical or confidential business information and/or software relating to the Equipment (collectively, "Software"), the Purchase Order will grant Lessor a license to use the Software a…
  - top hit: Exhibit 10.26  AGENCY AGREEMENT  THIS AGENCY AGREEMENT, dated November 9, 2005 ("Agreement"), between General Electric Capital Corporation, a Delaware corporation (together with its successors and assigns, if any, "Lesso…  (doc matches)
  - recall@10=0.75 precision@10=0.094, confidence=48.801, median chunk ≈ 503 chars

## partial span  (4 shown)

_the answer is only partly covered: chunk boundaries cut through the clause, or the answer is long compared with the chunk size_
- **b0055** `Consider the Intellectual Property Agreement for COVID-19 Treatment Development between Marv Enterprises, LLC, Premier Biomedical, Inc., and Technology Health, `
  - gold (1348 chars, cuad/PREMIERBIOMEDICALINC_05_14_2020-EX-10.2-INTELLECTUAL PROPERTY AGREEMENT.txt @3388): The licenses granted herein are exclusive worldwide licenses to:   1.         make, have made, use, lease, sell and import Licensed Products for the legal purposes of researching, developing, manufacturing, assembling, d…
  - top hit: Premier may partner with other organizations as needed to effectuate the development of technology in the Field of Covid-19 Treatments.   (c) Marv will have no direct role in the development of technology in the Field of…  (doc matches)
  - recall@10=0.07 precision@10=0.028, confidence=52.832, median chunk ≈ 503 chars
- **b0151** `Consider the Walabot HOME Reseller Agreement between Vayyar Imaging Ltd. and Inde Living Holdings, Inc.; Is there an anti-assignment clause in this contract?`
  - gold (316 chars, cuad/HealthcareIntegratedTechnologiesInc_20190812_8-K_EX-10.1_11776966_EX-10.1_Reseller Agreement.txt @15974): Supplier and/or Reseller may assign or novate this Agreement and the rights and obligations under it to any of its affiliates or upon any merger or acquisition or the sale of all or substantially all of its assets relati…
  - top hit: In consideration of the mutual covenants in this Assignment, and other good and valuable consideration, the Parties agree as follows: AGREEMENT 1. Assignment and Assumption. a. The Assignor hereby assigns, transfers, and…  (doc differs)
  - recall@10=0.24 precision@10=0.015, confidence=37.183, median chunk ≈ 503 chars
- **b0092** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Is there a cap on liability under this contract?`
  - gold (248 chars, cuad/KINGPHARMACEUTICALSINC_08_09_2006-EX-10.1-PROMOTION AGREEMENT.txt @85867): Except as set forth above, Depomed shall be under no liability whatsoever to compensate King or make any other payment to King for any decision to recall, initiate a market withdrawal or take any other corrective action …
  - top hit: Such liability shall not exceed the        other Party's contractual liability to its customers. The Parties        acknowledge that their contract of carriage with their customers provides        that liability for loss…  (doc differs)
  - recall@10=0.27 precision@10=0.089, confidence=22.054, median chunk ≈ 503 chars
- **b0085** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Does this contract include any revenue or profit-sharing arr`
  - gold (284 chars, cuad/KINGPHARMACEUTICALSINC_08_09_2006-EX-10.1-PROMOTION AGREEMENT.txt @98802): In consideration for King's performance of its obligations under this Agreement, Depomed shall pay promotion fees (the "Promotion Fees") to King as follows: following each Agreement Quarter during the Term, Depomed shall…
  - top hit:  purchase the 1000mg Formulation in commercial quantities under the BLS Supply Agreements, or (c) King's economic benefits hereunder.  ARTICLE VII  COMPENSATION  Section 7.1 Promotion Fees.  (a) In consideration for King…  (doc matches)
  - recall@10=0.39 precision@10=0.059, confidence=22.054, median chunk ≈ 503 chars

## right doc wrong section  (4 shown)

_right contract, wrong passage: vocabulary mismatch between the question and the clause, or a competing clause that mentions the same terms_
- **b0158** `Consider the Joint Venture Agreement between MJ Syndicated, Inc. and Simply Herbals for Manufacturing and Selling Health-Related Products; Can this contract be `
  - gold (94 chars, cuad/MJBIOTECH,INC_12_06_2018-EX-99.01-JOINT VENTURE AGREEMENT.txt @9312): Any Participant will have the right to voluntarily withdraw from the Joint Venture at any time…
  - top hit: All Eligible Contracts shall be deemed accepted by the Joint Venture Company and become a Transferred Contract on the date Loop delivers the Proposed Contract Notice for such Eligible Contract to the Joint Venture Compan…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=53.924, median chunk ≈ 503 chars
- **b0160** `Consider the Joint Venture Agreement between MJ Syndicated, Inc. and Simply Herbals for Manufacturing and Selling Health-Related Products; Are there any service`
  - gold (281 chars, cuad/MJBIOTECH,INC_12_06_2018-EX-99.01-JOINT VENTURE AGREEMENT.txt @16180): Each Participant must account to the Joint Venture for any benefit derived by that Participant without the consent of the other Participants from any transaction concerning the Joint Venture or any use by that Participan…
  - top hit: The rights and obligations of the JVP will be as stated in the applicable legislation of The State of Florida except as otherwise provided in this Agreement.  Name  A.  B.  1.      The firm name of the Joint Venture will…  (doc matches)
  - recall@10=0.00 precision@10=0.000, confidence=53.924, median chunk ≈ 503 chars
- **b0163** `Consider the Joint Venture Agreement between MJ Syndicated, Inc. and Simply Herbals for Manufacturing and Selling Health-Related Products; What are the insuranc`
  - gold (278 chars, cuad/MJBIOTECH,INC_12_06_2018-EX-99.01-JOINT VENTURE AGREEMENT.txt @19086): The Joint Venture may acquire insurance on behalf of any Participant, employee, agent or other person engaged in the business interest of the Joint Venture against any liability asserted against them or incurred by them …
  - top hit: 9.4    Each Party shall maintain the insurance coverages provided for in        paragraph 9.1 hereof, in full force and effect during the term of        this Agreement and covenants that nothing shall be done whereby any…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=53.924, median chunk ≈ 503 chars
- **b0166** `Consider the Agency Agreement for Asset Sale between The Bon-Ton Stores, Inc., GA Retail, Inc., Tiger Capital Group, LLC, and Wilmington Savings Fund Society, F`
  - gold (212 chars, cuad/BONTONSTORESINC_04_20_2018-EX-99.3-AGENCY AGREEMENT.txt @104235): This Agreement shall be governed by and interpreted in accordance with the laws of the State of Delaware without reference to any conflict of laws provisions thereof, except where governed by the Bankruptcy Code.…
  - top hit: This Agreement shall be governed by, and construed in accordance with, the laws of the State of New York, without giving effect to the conflict of laws principles thereof. For purposes of this  Source: DELTATHREE INC, S-…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=52.943, median chunk ≈ 503 chars

## wrong document  (4 shown)

_all top-k passages come from another contract: the query does not identify the contract strongly enough, or a similar clause in another contract outscored it_
- **b0013** `Consider the Service Agreement between Theravance Biopharma UK Limited and Brett Haumann; What is the expiration date of this contract?`
  - gold (323 chars, cuad/THERAVANCEBIOPHARMA,INC_05_08_2020-EX-10.2-SERVICE AGREEMENT.txt @4382): The Executive's employment with the Company will commence on the Commencement Date and shall continue, subject to the remaining terms of this Agreement, until terminated by either party giving the other the following min…
  - top hit: This Agreement shall commence on the Effective Date and continue in full force and effect until the end of the fifteenth (15th) Contract Year, and shall continue in full force and effect thereafter until terminated by ei…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=53.815, median chunk ≈ 503 chars
- **b0016** `Consider the Service Agreement between Theravance Biopharma UK Limited and Brett Haumann; Can this contract be terminated for convenience, and under what condit`
  - gold (319 chars, cuad/THERAVANCEBIOPHARMA,INC_05_08_2020-EX-10.2-SERVICE AGREEMENT.txt @18678): The Company may, in its sole and absolute discretion, terminate the Executive's employment under this Agreement at any time and with immediate effect by notifying the Executive that the Company is exercising its right un…
  - top hit: This Agreement begins on the Effective Date and shall continue indefinitely unless sooner terminated as provided in this Article 5. 5.2 Termination for Breach. If a Party commits a material breach of this Agreement, the …  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=52.226, median chunk ≈ 503 chars
- **b0017** `Consider the Service Agreement between Theravance Biopharma UK Limited and Brett Haumann; How is intellectual property ownership assigned in this contract?`
  - gold (302 chars, cuad/THERAVANCEBIOPHARMA,INC_05_08_2020-EX-10.2-SERVICE AGREEMENT.txt @16945): To the extent that the Company IP does not vest automatically in the Company the Executive hereby assigns all right, title and interest in the Company IP to the Company with full title guarantee by way of a present assig…
  - top hit: INTELLECTUAL PROPERTY RIGHTS        7.1 The Incorporated Technology Works shall be the sole property of On2, and all right, title and interest therein shall vest solely in On2 and shall be deemed to be a work made for hi…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=52.226, median chunk ≈ 503 chars
- **b0004** `Consider the Service Agreement between BicycleTX Ltd and Nigel Crockett for Chief Business Officer Position; Does this contract include any right of first refus`
  - gold (296 chars, cuad/BICYCLETHERAPEUTICSPLC_03_10_2020-EX-10.11-SERVICE AGREEMENT.txt @6235): On or as soon as practicable following the Effective Date, it is intended that you will be granted an option under the Option Plan to acquire 107,417 ordinary shares in the capital of BTL ("Shares") (representing approxi…
  - top hit: In the event of a contradiction between the terms of this Article 11 and any Support Services Agreement, the terms of the Support Services Agreement shall govern.  12. RIGHT OF FIRST REFUSAL; TERMINATION OF THE JOINT VEN…  (doc differs)
  - recall@10=0.00 precision@10=0.000, confidence=32.677, median chunk ≈ 503 chars

## wrongful abstentions (14 in total, up to 4 shown)

_a relevant passage exists but the top confidence fell below the threshold_
- **b0078** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; What is the expiration date of this contract?` confidence=22.054
- **b0082** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Does this contract include an exclusivity agreement?` confidence=22.054
- **b0084** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Is there an anti-assignment clause in this contract?` confidence=22.054
- **b0085** `Consider the Promotion Agreement between Depomed, Inc. and King Pharmaceuticals, Inc. for Glumetza; Does this contract include any revenue or profit-sharing arr` confidence=22.054
