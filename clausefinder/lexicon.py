"""Contract-domain query expansion.

Hand-written from public knowledge of common contract clause types (the 41 CUAD categories are
public). It contains no benchmark answers and no test-set information; whether it helps is decided
by the improvement loop on train (config key ``query.expand``).
"""
from __future__ import annotations

import re

_L = [
    (r"document name|title of (the )?(contract|agreement)", "agreement contract between"),
    (r"\bparties\b", "between by and party parties company corporation inc llc"),
    (r"agreement date|date of (the )?(contract|agreement)", "dated made entered into as of"),
    (r"effective date", "effective date as of commencement"),
    (r"expir|end of the (initial )?term|when does .*(end|expire)", "expire expiration terminate term period years"),
    (r"renew", "renew renewal extended extension successive automatically additional term"),
    (r"notice period|notice to (prevent|terminate)|non-?renewal", "notice days prior written non-renewal"),
    (r"governing law|governed by|applicable law|jurisdiction", "governed construed laws state courts jurisdiction"),
    (r"most favou?red", "most favored nation lowest price preferential best terms"),
    (r"non-?compete|\bcompet", "compete competing competitor competitive restricted business"),
    (r"exclusiv", "exclusive exclusively sole solely only"),
    (r"solicit.*(customer|client)", "solicit customers clients"),
    (r"solicit.*(employee|hire)|\bhire\b", "solicit employees hire personnel"),
    (r"disparag", "disparage disparaging negative statements"),
    (r"terminat\w* .*(convenience|without cause)|convenience", "terminate without cause convenience notice"),
    (r"right of first|\brofr\b|\brofo\b", "right first refusal offer negotiation"),
    (r"change of control", "change control merger acquisition assign"),
    (r"assign", "assign assignment transfer consent"),
    (r"revenue|profit shar|royalt", "revenue profit share royalty royalties percent"),
    (r"price", "price pricing fees prices increase"),
    (r"minimum", "minimum purchase commitment volume"),
    (r"volume", "volume cap limit maximum"),
    (r"\bip\b|intellectual property|derivative", "intellectual property ownership owned title work product derivative"),
    (r"joint", "jointly owned joint ownership intellectual property"),
    (r"licen[sc]", "license grant licensed rights"),
    (r"transferable", "transferable transfer assign"),
    (r"affiliate", "affiliate affiliates subsidiary controlled"),
    (r"perpetual|irrevocable|unlimited", "perpetual irrevocable unlimited worldwide"),
    (r"sublicens", "sublicense sublicensable sublicensing third party"),
    (r"source code|escrow", "source code escrow release deposit"),
    (r"post-?termination", "following after termination survive services"),
    (r"audit", "audit inspect books records examine"),
    (r"uncapped|cap on|liability cap|limitation of liab", "liability limited cap aggregate exceed damages"),
    (r"liquidated", "liquidated damages penalty amount"),
    (r"warrant", "warranty warrants warranted defects period"),
    (r"insurance", "insurance insured coverage policy"),
    (r"covenant not to sue", "covenant not sue claim challenge"),
    (r"third[- ]party beneficiar", "third party beneficiary beneficiaries rights"),
    (r"indemnif", "indemnify indemnification hold harmless losses claims"),
    (r"confidential", "confidential confidentiality disclose proprietary information"),
    (r"terminat", "terminate termination breach cause"),
]
LEXICON = [(re.compile(p, re.I), terms) for p, terms in _L]


def expand_terms(question: str) -> str:
    seen, out = set(), []
    for rx, terms in LEXICON:
        if rx.search(question):
            for t in terms.split():
                if t not in seen:
                    seen.add(t)
                    out.append(t)
    return " ".join(out)
