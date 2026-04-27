https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/data

其中的publications.csv 
- Contains the raw text of about 880 scholarly publications containing translations from Old Assyrian into multiple modern languages. The texts were produced via OCR with LLM postprocessing. You may attempt to extract these translations and align them with the transliterations in published_texts.csv. Note that the translations often are given in a language other than English.

之所以不用指定的training.csv是因为几千条数据量对语言训练太少
直接用出版数据llm进行清洗