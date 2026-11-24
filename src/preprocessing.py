# Text cleaning and the train/validation split.
import re
import pandas as pd
from sklearn.model_selection import train_test_split


# collapses 3+ repeated letters to 2 and removes punctuation (keeps apostrophes)
def clean_text(text: str) -> str:
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)      # 3+ repeats -> 2
    text = re.sub(r"[^a-zA-Z0-9\s']", '', text)     # keep letters/digits/apostrophes

    return text.strip()


# adds the clean_review column
def preprocess_dataframe(df: pd.DataFrame, text_col: str = "review") -> pd.DataFrame:
    df = df.copy()
    df["clean_review"] = df[text_col].apply(clean_text)
    return df


# splits off a validation set and keeps the class proportions
def stratified_split(df: pd.DataFrame, label_col: str = "label", val_size: float = 0.10, seed: int = 42):
    train_df, val_df = train_test_split(
        df,
        test_size=val_size,
        stratify=df[label_col],
        random_state=seed
    )
    return train_df, val_df