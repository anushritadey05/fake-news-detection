import sys
import os
import pytest

# Ensure repo root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.utils.preprocess import TextPreprocessor


@pytest.fixture(scope="module")
def preprocessor():
    return TextPreprocessor()


def test_clean_text_lowercases(preprocessor):
    result = preprocessor.clean_text("HELLO WORLD")
    assert result == "hello world"


def test_clean_text_removes_urls(preprocessor):
    result = preprocessor.clean_text("Visit https://example.com for more info")
    assert "https" not in result
    assert "example" not in result


def test_clean_text_removes_special_chars(preprocessor):
    result = preprocessor.clean_text("Hello, World! #breaking @news $100")
    assert "," not in result
    assert "!" not in result
    assert "#" not in result
    assert "@" not in result
    assert "$" not in result


def test_clean_text_removes_numbers(preprocessor):
    result = preprocessor.clean_text("There are 123 items costing 45.67 dollars")
    assert "123" not in result
    assert "45" not in result


def test_clean_text_strips_whitespace(preprocessor):
    result = preprocessor.clean_text("  too   many   spaces  ")
    assert result == result.strip()
    assert "  " not in result


def test_clean_text_empty_string(preprocessor):
    assert preprocessor.clean_text("") == ""


def test_clean_text_none(preprocessor):
    result = preprocessor.clean_text(None)
    assert isinstance(result, str)


def test_remove_stopwords_removes_common_words(preprocessor):
    result = preprocessor.remove_stopwords("the quick brown fox jumps over the lazy dog")
    for stop_word in ["the", "over"]:
        assert stop_word not in result.split()


def test_remove_stopwords_preserves_content_words(preprocessor):
    result = preprocessor.remove_stopwords("scientists discover new vaccine treatment")
    assert "scientists" in result
    assert "discover" in result
    assert "vaccine" in result
    assert "treatment" in result


def test_remove_stopwords_empty_string(preprocessor):
    assert preprocessor.remove_stopwords("") == ""


def test_preprocess_pipeline(preprocessor):
    text = "The GOVERNMENT is secretly putting CHEMICALS in Water Supply! Visit http://fakeclaims.com"
    result = preprocessor.preprocess(text)
    assert result == result.lower()
    assert "http" not in result
    assert "!" not in result
    # Stopwords removed
    assert "the" not in result.split()
    assert "is" not in result.split()
    assert "in" not in result.split()


def test_preprocess_long_text(preprocessor):
    long_text = "Scientists discover new treatments " * 200
    result = preprocessor.preprocess(long_text)
    assert isinstance(result, str)
    assert len(result) > 0
