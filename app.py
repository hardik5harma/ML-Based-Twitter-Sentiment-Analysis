import datetime as dt
import os
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.fetch import fetch_tweets
from src.sentiment import add_sentiment_columns
from src.cache import read_cache, write_cache

# Load environment variables from .env file
load_dotenv()

st.set_page_config(page_title="Twitter Sentiment Dashboard", layout="wide")

st.title("Realtime Twitter Sentiment Analysis Dashboard")

# Require API credentials
bearer_token = os.getenv("TWITTER_BEARER_TOKEN")
if not bearer_token:
	st.error("""
	**Twitter API credentials not found!**
	
	Please create a `.env` file with your `TWITTER_BEARER_TOKEN`.
	See README for instructions.
	""")
	st.stop()

with st.sidebar:
	st.header("Inputs")
	mode = st.selectbox("Search mode", ["Keyword", "Username"], index=0)
	query = st.text_input("Keyword or @username", placeholder="openai or @sundarpichai")

	col1, col2 = st.columns(2)
	with col1:
		# Twitter API only allows last 7 days, so limit the date range
		max_start_date = dt.date.today() - dt.timedelta(days=7)
		start_date: Optional[dt.date] = st.date_input(
			"From", 
			value=dt.date.today() - dt.timedelta(days=3),
			max_value=dt.date.today() - dt.timedelta(days=1),
			min_value=max_start_date
		)
	with col2:
		end_date: Optional[dt.date] = st.date_input(
			"To", 
			value=dt.date.today() - dt.timedelta(days=1),
			max_value=dt.date.today() - dt.timedelta(days=1),
			min_value=max_start_date
		)

	lang = st.selectbox("Language (optional)", ["", "en", "hi", "es", "fr", "de", "ja", "pt", "ar"])
	max_tweets = st.slider("Max tweets", min_value=1, max_value=100, value=50, step=1)

	use_cache = st.checkbox("Use cache (disk)", value=True)
	cache_ttl_min = st.slider("Cache TTL (minutes)", min_value=1, max_value=60, value=15, step=1, disabled=not use_cache)

	go = st.button("Fetch & Analyze", type="primary")


def _normalize_query(mode: str, query: str, lang: str) -> str:
	parts = []
	q = (query or "").strip()
	if mode == "Keyword" and q:
		parts.append(q)
	elif mode == "Username" and q:
		handle = q[1:] if q.startswith("@") else q
		parts.append(f"from:{handle}")
	if lang:
		parts.append(f"lang:{lang}")
	return " ".join(parts)


def _perform_fetch(mode: str, query: str, start_date: dt.date, end_date: dt.date, lang: str, max_tweets: int) -> pd.DataFrame:
	kwargs = {
		"keyword": query if mode == "Keyword" else None,
		"username": (query[1:] if query.startswith("@") else query) if mode == "Username" else None,
		"start_date": start_date,
		"end_date": end_date,
		"lang": lang or None,
		"max_tweets": int(max_tweets),
	}
	return fetch_tweets(**kwargs)


def render_overview(df: pd.DataFrame):
	colA, colB, colC, colD = st.columns(4)
	colA.metric("Tweets", f"{len(df):,}")
	colB.metric("Retweets", f"{int(df['retweetCount'].sum()):,}")
	colC.metric("Likes", f"{int(df['likeCount'].sum()):,}")
	colD.metric("Replies", f"{int(df['replyCount'].sum()):,}")


def render_charts(df: pd.DataFrame):
	col1, col2 = st.columns(2)
	with col1:
		fig = px.bar(
			df.groupby("sentiment").size().reset_index(name="count").sort_values("count", ascending=False),
			x="sentiment",
			y="count",
			color="sentiment",
			title="Sentiment Distribution",
		)
		st.plotly_chart(fig, use_container_width=True)
	with col2:
		by_day = df.assign(date_only=df["date"].dt.date).groupby(["date_only", "sentiment"]).size().reset_index(name="count")
		fig2 = px.line(by_day, x="date_only", y="count", color="sentiment", markers=True, title="Sentiment over Time")
		st.plotly_chart(fig2, use_container_width=True)

	col3, col4 = st.columns(2)
	with col3:
		fig3 = px.histogram(df, x=df["date"], nbins=30, title="Tweets over Time")
		st.plotly_chart(fig3, use_container_width=True)
	with col4:
		fig4 = px.bar(
			df.groupby("lang").size().reset_index(name="count").sort_values("count", ascending=False).head(10),
			x="lang",
			y="count",
			title="Top Languages",
		)
		st.plotly_chart(fig4, use_container_width=True)


if go:
	if not query.strip():
		st.warning("Enter a keyword or @username to search")
		st.stop()
	try:
		with st.spinner("Fetching tweets..."):
			norm_query = _normalize_query(mode, query, lang)
			start_iso = start_date.isoformat() if start_date else None
			end_iso = end_date.isoformat() if end_date else None
			df: Optional[pd.DataFrame] = None
			if use_cache:
				cached = read_cache(norm_query, start_iso, end_iso, lang or None, ttl_seconds=cache_ttl_min * 60)
				if cached is not None:
					df = cached
			if df is None:
				df = _perform_fetch(mode, query.strip(), start_date, end_date, lang, max_tweets)
				if use_cache and df is not None and not df.empty:
					write_cache(df, norm_query, start_iso, end_iso, lang or None)

		if df is None or df.empty:
			st.info("No tweets found for the given filters.")
			st.stop()

		with st.spinner("Analyzing sentiment..."):
			df = add_sentiment_columns(df)

		st.subheader("Overview")
		render_overview(df)

		st.subheader("Visualizations")
		render_charts(df)

		st.subheader("Sample Tweets")
		st.dataframe(
			df[["date", "username", "content", "sentiment", "sentiment_score", "retweetCount", "likeCount"]]
				.sort_values("date", ascending=False)
				.head(100),
			use_container_width=True,
			hide_index=True,
		)
	except Exception as e:
		st.error(f"Error: {e}")
else:
	st.info("Set filters and click 'Fetch & Analyze' to get started.")
