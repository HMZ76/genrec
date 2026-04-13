import pandas as pd

df = pd.read_parquet("/opt/data/private/hmz/rec/grec/genrec/dataset/amazon/processed/beauty/item_emb_sentence-t5-base.parquet")
print(df)