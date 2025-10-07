from functools import lru_cache
from typing import List, Tuple

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


@lru_cache(maxsize=1)
def _load_vader() -> SentimentIntensityAnalyzer:
	return SentimentIntensityAnalyzer()


def predict_sentiment_vader(texts: List[str]) -> List[Tuple[str, float]]:
	"""Return (label, score) for each text using VADER sentiment analysis."""
	if not texts:
		return []
	
	analyzer = _load_vader()
	results: List[Tuple[str, float]] = []
	
	for text in texts:
		scores = analyzer.polarity_scores(text)
		compound = scores['compound']
		
		if compound >= 0.05:
			label = 'POSITIVE'
			score = compound
		elif compound <= -0.05:
			label = 'NEGATIVE'
			score = abs(compound)
		else:
			label = 'NEUTRAL'
			score = 1 - abs(compound)
		
		results.append((label, float(score)))
	
	return results


def predict_sentiment_transformer(texts: List[str], batch_size: int = 32) -> List[Tuple[str, float]]:
	"""Return (label, score) for each text using transformer model."""
	try:
		from transformers import AutoModelForSequenceClassification, AutoTokenizer, TextClassificationPipeline
		# Lazy import torch to avoid initializing torch.classes at module import time
		try:
			import torch  # type: ignore
			cuda_available = torch.cuda.is_available()
		except Exception:
			cuda_available = False
		
		MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
		
		@lru_cache(maxsize=1)
		def _load_pipeline() -> TextClassificationPipeline:
			device = 0 if cuda_available else -1
			tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
			model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
			return TextClassificationPipeline(model=model, tokenizer=tokenizer, device=device, top_k=None)

		if not texts:
			return []
		
		pipe = _load_pipeline()
		results: List[Tuple[str, float]] = []
		
		for i in range(0, len(texts), batch_size):
			chunk = texts[i : i + batch_size]
			outputs = pipe(chunk)
			for out in outputs:
				label = out["label"]
				score = out["score"]
				results.append((label.upper(), float(score)))
		
		return results
	
	except Exception as e:
		# Fallback to VADER on any transformer-related failure
		return predict_sentiment_vader(texts)


def predict_sentiment(texts: List[str], batch_size: int = 32) -> List[Tuple[str, float]]:
	"""Return (label, score) for each text. Tries transformer first, falls back to VADER."""
	try:
		return predict_sentiment_transformer(texts, batch_size)
	except Exception:
		return predict_sentiment_vader(texts)


def add_sentiment_columns(df: pd.DataFrame, text_col: str = "content") -> pd.DataFrame:
	if df.empty:
		return df.assign(sentiment=[], sentiment_score=[])
	preds = predict_sentiment(df[text_col].astype(str).tolist())
	labels, scores = zip(*preds) if preds else ([], [])
	df = df.copy()
	df["sentiment"] = list(labels)
	df["sentiment_score"] = list(scores)
	return df
