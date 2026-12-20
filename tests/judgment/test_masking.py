"""PII masking: emails, phone numbers, spoken digits, self-introduced names, stable tags, ordinary amounts untouched."""
from app.checks.masking import Masker


def mask(text):
    return Masker().mask(text)


def test_email_is_masked():
    assert mask("mail me at ravi.kumar+mba@gmail.com please") == "mail me at <EMAIL_1> please"


def test_spoken_email_is_masked():
    assert mask("it is ravi at gmail dot com") == "it is <EMAIL_1>"


def test_ten_digit_phone_is_masked():
    assert mask("call me on 9876543210 tonight.") == "call me on <NUMBER_1> tonight."


def test_phone_with_country_code_and_spaces_is_masked():
    assert mask("my number is +91 98765 43210") == "my number is <NUMBER_1>"


def test_spoken_english_digits_are_masked():
    out = mask("my number is nine eight seven six five four three two one zero thanks")
    assert out == "my number is <NUMBER_1> thanks"


def test_spoken_hindi_digits_are_masked():
    out = mask("mera number hai नौ आठ सात छह पांच चार तीन दो एक शून्य ok")
    assert out == "mera number hai <NUMBER_1> ok"


def test_my_name_is_is_masked():
    assert mask("my name is Ravi Kumar") == "my name is <PERSON_1>"


def test_mera_naam_roman_is_masked():
    assert mask("mera naam Priya hai") == "mera naam <PERSON_1> hai"


def test_mera_naam_devanagari_is_masked():
    assert mask("मेरा नाम राहुल है") == "मेरा नाम <PERSON_1> है"


def test_same_value_gets_same_tag_within_a_call():
    out = mask("phone 98765-43210 and again 9876543210; mail ravi@x.io and ravi@x.io")
    assert out == "phone <NUMBER_1> and again <NUMBER_1>; mail <EMAIL_1> and <EMAIL_1>"


def test_same_name_in_both_languages_gets_same_tag():
    out = mask("my name is Ravi Kumar, mera naam Ravi Kumar hai")
    assert out == "my name is <PERSON_1>, mera naam <PERSON_1> hai"


def test_different_values_get_different_tags():
    assert mask("9876543210 and 9123456789") == "<NUMBER_1> and <NUMBER_2>"


def test_tags_restart_for_each_masker():
    assert Masker().mask("9876543210") == "<NUMBER_1>"
    assert Masker().mask("9123456789") == "<NUMBER_1>"


def test_ordinary_fee_amounts_are_untouched():
    text = ("Fee is 2.5 lakh for 2 years, EMI 15000 per month, total 1000000 rupees, "
            "Rs 1,20,000 scholarship 50%, course of 10 modules")
    assert mask(text) == text
