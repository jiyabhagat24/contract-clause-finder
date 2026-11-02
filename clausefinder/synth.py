"""Synthetic CUAD-format benchmark for offline smoke tests.

NUMBERS FROM THIS DATA MEAN NOTHING. It exists only to exercise the code (offsets, splits, loop)
when the real LegalBench-RAG download is not available. Never report metrics from it.

Writes  <out>/benchmarks/cuad.json  and  <out>/corpus/cuad/*.txt  in the real layout.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CLAUSES = {
    "exclusivity": (
        ["Is there an exclusivity requirement in this agreement?", "Does the contract grant exclusive rights to one party?"],
        ["During the Term, {a} shall be the exclusive distributor of the Products in the Territory and {b} shall not appoint any other distributor.",
         "{b} grants {a} the sole and exclusive right to market the Software, and shall not license it to any third party during the Term.",
         "The rights granted herein are exclusive and {b} agrees not to supply competing products to any other reseller."]),
    "governing_law": (
        ["What law governs this agreement?", "Which jurisdiction's laws apply to the contract?"],
        ["This Agreement shall be governed by and construed in accordance with the laws of the State of {state}, without regard to conflict of law principles.",
         "The validity and interpretation of this Agreement are governed by the laws of {state}, and the courts of {state} have exclusive jurisdiction.",
         "Any dispute shall be resolved under the laws of the State of {state} and heard in its courts."]),
    "termination_convenience": (
        ["Can either party terminate for convenience?", "Is there a right to terminate without cause?"],
        ["Either party may terminate this Agreement for convenience upon {n} days prior written notice to the other party.",
         "{a} may, at any time and without cause, terminate this Agreement by giving {b} {n} days written notice.",
         "Each party reserves the right to end this Agreement without cause upon {n} days notice."]),
    "ip_ownership": (
        ["Who owns the intellectual property in derivative works?", "Which party owns IP created under this agreement?"],
        ["All intellectual property rights in derivative works created under this Agreement shall be owned solely by {a}.",
         "Title to any work product and derivative works developed hereunder shall vest in {a}, and {b} hereby assigns all such rights to {a}.",
         "{b} acknowledges that {a} owns all right, title and interest in improvements and derivative works."]),
    "sublicense": (
        ["Does the agreement allow sublicensing to third parties?", "Can the licensee sublicense the rights granted?"],
        ["{a} may sublicense the rights granted hereunder to its affiliates and to third party platforms with the prior written consent of {b}.",
         "The license is non-transferable and {a} shall have no right to sublicense to any third party without written approval.",
         "{a} is permitted to grant sublicenses of the Licensed Content to distribution partners in the Territory."]),
    "liability_cap": (
        ["Is there a cap on liability?", "What is the limitation on damages?"],
        ["In no event shall either party's aggregate liability under this Agreement exceed the fees paid in the twelve months preceding the claim.",
         "The total liability of {a} arising out of this Agreement is limited to the amounts actually paid to {a} hereunder.",
         "Neither party shall be liable for indirect damages and aggregate liability is capped at the total fees paid."]),
    "renewal": (
        ["What is the renewal term?", "Does the agreement renew automatically?"],
        ["This Agreement shall automatically renew for successive one year terms unless either party gives notice of non-renewal {n} days before expiration.",
         "The initial term of {n} months will be extended for additional renewal periods of equal length unless terminated.",
         "Following the initial term this Agreement renews automatically for successive renewal terms."]),
    "non_compete": (
        ["Is there a non-compete restriction?", "Are the parties restricted from competing?"],
        ["During the Term and for one year thereafter, {b} shall not, directly or indirectly, engage in any business that competes with {a}.",
         "{a} agrees not to compete with {b} in the Territory and shall not solicit its customers for a period of {n} months.",
         "Neither party shall engage in competing activities within the Territory during the Term."]),
}

FILLER = [
    "This Agreement constitutes the entire understanding between the parties and supersedes all prior discussions, negotiations and agreements.",
    "Any notice required hereunder shall be in writing and delivered by hand, by courier or by registered mail to the address set out above.",
    "The headings in this Agreement are for convenience only and shall not affect its interpretation.",
    "If any provision of this Agreement is held invalid, the remaining provisions shall continue in full force and effect.",
    "Each party shall keep confidential the non-public information of the other party and use it solely for the purposes of this Agreement.",
    "The parties are independent contractors and nothing herein creates a partnership, joint venture or agency relationship.",
    "Payment shall be made within thirty days of receipt of a valid invoice, in the currency specified in the applicable order.",
    "Neither party shall be liable for delay caused by events beyond its reasonable control, including natural disasters and strikes.",
    "This Agreement may be executed in counterparts, each of which shall be deemed an original and all of which together form one instrument.",
    "A waiver of any breach shall not be construed as a waiver of any subsequent breach of the same or another provision.",
    "Each party represents that it has full corporate power and authority to enter into this Agreement and perform its obligations.",
    "The Products shall be delivered in accordance with the specifications and delivery schedule agreed in the applicable purchase order.",
    "Each party shall comply with all applicable laws and regulations in connection with its performance under this Agreement.",
    "Definitions used in this Agreement have the meanings given to them in Article I unless the context requires otherwise.",
]
STATES = ["Delaware", "New York", "California", "Texas", "Florida", "Illinois"]
NAMES = ["Alderwick Systems", "Brightwater Media", "Corvane Holdings", "Dunmere Labs", "Eastgate Foods", "Fairhaven Energy",
         "Glenrose Pharma", "Hartwell Logistics", "Ironbridge Software", "Juniper Networks Group", "Kestrel Retail", "Lakeview Studios"]


def generate(out: str | Path, n_docs: int = 60, seed: int = 7) -> dict:
    rng = random.Random(seed)
    out = Path(out)
    (out / "benchmarks").mkdir(parents=True, exist_ok=True)
    (out / "corpus" / "cuad").mkdir(parents=True, exist_ok=True)
    tests = []
    for d in range(n_docs):
        a, b = rng.sample(NAMES, 2)
        kind = rng.choice(["SOFTWARE LICENSE AGREEMENT", "DISTRIBUTION AGREEMENT", "SERVICES AGREEMENT", "CONTENT LICENSE AGREEMENT"])
        title = f"{a.upper().replace(' ', '')}_{d:02d}_{kind}"
        fp = f"cuad/{title}.txt"
        cats = rng.sample(sorted(CLAUSES), rng.randint(4, 6))
        paras = [kind, f"This {kind.title()} is made as of January {rng.randint(1, 28)}, 20{rng.randint(1, 19):02d}, between {a} and {b}."]
        spans = {}
        body = [("ARTICLE I. DEFINITIONS", None)]
        items = [("filler", f) for f in rng.sample(FILLER, 5)] + [("clause", c) for c in cats]
        rng.shuffle(items)
        for i, (t, v) in enumerate(items, 1):
            body.append((f"{i}. {'General Provisions' if t == 'filler' else v.replace('_', ' ').title()}", None))
            if t == "filler":
                body.append((v, None))
            else:
                tpl = rng.choice(CLAUSES[v][1]).format(a=a, b=b, state=rng.choice(STATES), n=rng.choice([30, 60, 90]))
                body.append((tpl, v))
                body.append((rng.choice(FILLER), None))
        text, pos = "", 0
        for p in paras:
            text += p + "\n\n"
        for p, cat in body:
            start = len(text)
            text += p
            if cat:
                spans[cat] = (start, len(text))
            text += "\n\n"
        (out / "corpus" / "cuad" / f"{title}.txt").write_text(text, encoding="utf-8")
        for cat, (s, e) in spans.items():
            q = rng.choice(CLAUSES[cat][0])
            if rng.random() < 0.5:
                q = f"Consider the {title.replace('_', ' ')}; {q}"
            tests.append({"query": q, "snippets": [{"file_path": fp, "span": [s, e], "answer": text[s:e]}]})
    (out / "benchmarks" / "cuad.json").write_text(json.dumps({"tests": tests}), encoding="utf-8")
    return {"docs": n_docs, "queries": len(tests)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--docs", type=int, default=60)
    a = ap.parse_args()
    print(generate(a.out, a.docs), "->", a.out)


if __name__ == "__main__":
    main()
