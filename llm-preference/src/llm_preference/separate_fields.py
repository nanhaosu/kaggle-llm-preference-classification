from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def _word_vectorizer(max_features: int, min_df: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )


def _char_vectorizer(max_features: int, min_df: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
    )


def build_separate_field_pipeline(
    min_df: int = 3,
    max_features: tuple[int, int, int] = (20_000, 40_000, 40_000),
    regularization_c: float = 0.2,
) -> Pipeline:
    prompt_features, response_a_features, response_b_features = max_features
    features = ColumnTransformer(
        [
            ("prompt", _word_vectorizer(prompt_features, min_df), "prompt"),
            (
                "response_a",
                _word_vectorizer(response_a_features, min_df),
                "response_a",
            ),
            (
                "response_b",
                _word_vectorizer(response_b_features, min_df),
                "response_b",
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LogisticRegression(
                    solver="saga",
                    C=regularization_c,
                    max_iter=300,
                    random_state=42,
                ),
            ),
        ]
    )


def build_separate_field_word_char_pipeline(
    min_df: int = 3,
    word_max_features: tuple[int, int, int] = (20_000, 40_000, 40_000),
    char_max_features: tuple[int, int, int] = (20_000, 40_000, 40_000),
    regularization_c: float = 0.2,
) -> Pipeline:
    fields = ("prompt", "response_a", "response_b")
    transformers = []
    for field, word_limit, char_limit in zip(
        fields, word_max_features, char_max_features, strict=True
    ):
        transformers.append(
            (f"{field}_word", _word_vectorizer(word_limit, min_df), field)
        )
        transformers.append(
            (f"{field}_char", _char_vectorizer(char_limit, min_df), field)
        )
    return Pipeline(
        [
            ("features", ColumnTransformer(transformers)),
            (
                "classifier",
                LogisticRegression(
                    solver="saga",
                    C=regularization_c,
                    max_iter=300,
                    random_state=42,
                ),
            ),
        ]
    )
