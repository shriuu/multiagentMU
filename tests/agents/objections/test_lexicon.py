import pytest

from app.agents.objections import lexicon
from app.contracts import Transcript, check_evidence, MatchKind
from app.contracts.objections import Category as C, Escalation, Severity


def tr(*turns):
    return Transcript.from_text("c", "\n".join(f"[{i}] {s}: {t}" for i, (s, t) in enumerate(turns)))


def cats(*turns):
    return {o.category for o in lexicon.detect(tr(("counsellor", "Hello"), *turns))}


@pytest.mark.parametrize("text,cat", [
    ("That is too expensive", C.FEES), ("Bahut mehnga hai ye", C.FEES), ("fees zyada hai", C.FEES), ("We cannot afford this", C.FEES),
    ("itna afford nahi kar sakte", C.FEES), ("ye budget se bahar hai", C.FEES), ("बहुत महंगा है", C.FEES), ("फीस बहुत ज्यादा है", C.FEES),
    ("Is there any scholarship?", C.SCHOLARSHIP_OR_LOAN), ("EMI option hai kya", C.SCHOLARSHIP_OR_LOAN), ("हमें लोन चाहिए", C.SCHOLARSHIP_OR_LOAN),
    ("What is the ROI?", C.PLACEMENTS_AND_RETURN), ("placement guarantee hai kya", C.PLACEMENTS_AND_RETURN), ("Is it worth it?", C.PLACEMENTS_AND_RETURN),
    ("Am I eligible?", C.ELIGIBILITY), ("mere paas work experience nahi hai", C.ELIGIBILITY), ("I have a backlog", C.ELIGIBILITY),
    ("mere paas time nahi hai", C.TIME_COMMITMENT), ("job ke saath ho jayega?", C.TIME_COMMITMENT), ("मेरे पास समय नहीं है", C.TIME_COMMITMENT),
    ("Do I have to relocate?", C.RELOCATION), ("Mumbai shift hona padega?", C.RELOCATION), ("hostel milega?", C.RELOCATION),
    ("Ghar pe puchna padega", C.FAMILY_APPROVAL), ("papa se baat karni hai", C.FAMILY_APPROVAL), ("घर पर पूछना पड़ेगा", C.FAMILY_APPROVAL),
    ("I am also looking at ISB", C.COMPARING_PROGRAMMES), ("doosre college bhi dekh raha hoon", C.COMPARING_PROGRAMMES),
    ("Is this recognised by UGC?", C.CREDIBILITY), ("mujhe bharosa nahi hai", C.CREDIBILITY), ("भरोसा नहीं है", C.CREDIBILITY),
    ("Will this help my career switch?", C.CAREER_FIT), ("mera field alag hai", C.CAREER_FIT), ("ये काम आएगा क्या", C.CAREER_FIT),
    ("sochna padega", C.OTHER), ("let me think about it", C.OTHER),
])
def test_prospect_phrase_detected(text, cat):
    assert cat in cats(("student", text))


@pytest.mark.parametrize("text", ["Fees mehnga nahi hai", "not expensive at all", "fees kam hai, theek hai", "it is cheap", "affordable hai"])
def test_negated_or_positive_price_remarks_are_not_fee_objections(text):
    assert C.FEES not in cats(("student", text))


def test_counsellor_raised_concern_is_not_the_prospects():
    t = tr(("counsellor", "Many find the fee too expensive, need a loan, or worry about relocation and placements."), ("student", "okay"))
    assert lexicon.detect(t) == []


def test_explicit_vs_indirect_and_severity():
    o = {x.category: x for x in lexicon.detect(tr(("counsellor", "Hi"), ("student", "We cannot afford this. Ghar pe puchna padega.")))}
    assert o[C.FEES].explicit and o[C.FEES].severity is Severity.HIGH
    assert not o[C.FAMILY_APPROVAL].explicit


def test_repeated_fee_questions_become_indirect_fee_objection_single_question_does_not():
    two = lexicon.detect(tr(("counsellor", "Hi"), ("student", "Fees kitni hai?"), ("counsellor", "12 lakh"), ("student", "Aur fees kitni hogi with EMI?")))
    fee = [o for o in two if o.category is C.FEES]
    assert fee and not fee[0].explicit and len(fee[0].evidence) == 2
    one = lexicon.detect(tr(("counsellor", "Hi"), ("student", "Fees kitni hai?")))
    assert not [o for o in one if o.category is C.FEES]


@pytest.mark.parametrize("text,esc", [
    ("I want a refund", Escalation.REFUND), ("mujhe paisa wapas chahiye", Escalation.REFUND), ("पैसे वापस चाहिए", Escalation.REFUND),
    ("You cheated me", Escalation.COMPLAINT), ("aapne dhoka diya", Escalation.COMPLAINT), ("मुझे शिकायत करनी है", Escalation.COMPLAINT),
    ("your brochure was misleading", Escalation.COMPLAINT),
    ("I feel hopeless", Escalation.DISTRESS), ("I am very stressed", Escalation.DISTRESS), ("मुझे डिप्रेशन है", Escalation.DISTRESS),
    ("I want to die", Escalation.DISTRESS), ("marna chahta hoon", Escalation.DISTRESS),
])
def test_escalations_always_detected(text, esc):
    out = lexicon.detect(tr(("counsellor", "Hi"), ("student", text)))
    assert [o for o in out if o.escalation is esc], text


def test_escalation_is_its_own_objection_not_hidden_in_fee_objection():
    out = lexicon.detect(tr(("counsellor", "Hi"), ("student", "Too expensive. I want a refund.")))
    fee = [o for o in out if o.category is C.FEES]
    assert len(fee) == 2 and {o.escalation for o in fee} == {None, Escalation.REFUND}


def test_refund_policy_question_is_still_human_routed_but_medium():
    o = [x for x in lexicon.detect(tr(("counsellor", "Hi"), ("student", "What is your refund policy?"))) if x.escalation][0]
    assert o.escalation is Escalation.REFUND and o.severity is Severity.MEDIUM


def test_evidence_is_exact_prospect_substring_one_per_turn_max_three():
    t = tr(("counsellor", "Hi"), ("student", "Bahut mehnga hai, itna mehnga nahi chalega, too expensive honestly"),
           ("student", "fees zyada hai"), ("student", "can't afford it"), ("student", "mehnga hai"))
    fee = [o for o in lexicon.detect(t) if o.category is C.FEES and not o.escalation][0]
    assert len(fee.evidence) <= 3 and len({e.turn_id for e in fee.evidence}) == len(fee.evidence)
    for e in fee.evidence:
        assert check_evidence(t, e, require_prospect=True).match is MatchKind.EXACT


def test_at_most_one_objection_per_category_plus_escalations():
    out = lexicon.detect(tr(("counsellor", "Hi"), ("student", "too expensive"), ("student", "mehnga hai"), ("student", "cannot afford")))
    assert [o.category for o in out].count(C.FEES) == 1
