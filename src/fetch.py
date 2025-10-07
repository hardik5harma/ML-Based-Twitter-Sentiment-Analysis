import datetime as dt
import os
import time
from typing import List, Optional

import pandas as pd
import tweepy
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


def fetch_tweets(
	*,
	keyword: Optional[str] = None,
	username: Optional[str] = None,
	start_date: Optional[dt.date] = None,
	end_date: Optional[dt.date] = None,
	lang: Optional[str] = None,
	max_tweets: int = 200,
) -> pd.DataFrame:
	"""Fetch tweets using Twitter API v2 and return a normalized DataFrame.

	Requires Twitter API credentials in environment variables:
	- TWITTER_BEARER_TOKEN
	"""
	if not keyword and not username:
		raise ValueError("Provide either a keyword or a username")
	if keyword and username:
		raise ValueError("Provide only one of keyword or username, not both")

	bearer_token = os.getenv("TWITTER_BEARER_TOKEN")
	if not bearer_token:
		raise ValueError(
			"Twitter API credentials not found. Please set TWITTER_BEARER_TOKEN environment variable. "
			"Get your bearer token from https://developer.twitter.com/en/portal/dashboard"
		)

	# Do NOT auto-sleep on rate limits; raise TooManyRequests instead
	client = tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=False)

	# Build search query
	query_parts = []
	if keyword:
		query_parts.append(keyword)
	if username:
		query_parts.append(f"from:{username}")
	if lang:
		query_parts.append(f"lang:{lang}")
	query = " ".join(query_parts)

	# Convert dates to ISO format with proper timezone handling
	start_time = None
	end_time = None
	now = dt.datetime.utcnow()

	if start_date:
		# Ensure start_time is at least 10 seconds ago and within last 7 days
		start_datetime = dt.datetime.combine(start_date, dt.time.min)
		seven_days_ago = now - dt.timedelta(days=7)
		if start_datetime < seven_days_ago:
			start_datetime = seven_days_ago
		start_time = start_datetime.isoformat() + "Z"

	if end_date:
		# Ensure end_time is at least 10 seconds before current time
		end_datetime = dt.datetime.combine(end_date, dt.time.max)
		if end_datetime > now - dt.timedelta(seconds=10):
			end_datetime = now - dt.timedelta(seconds=10)
		end_time = end_datetime.isoformat() + "Z"

	# Twitter API requires max_results between 10 and 100. We'll fetch once and slice.
	api_max_results = max(10, min(100, int(max_tweets)))

	try:
		resp = client.search_recent_tweets(
			query=query,
			tweet_fields=["created_at", "public_metrics", "lang", "author_id"],
			user_fields=["username", "name"],
			expansions=["author_id"],
			start_time=start_time,
			end_time=end_time,
			max_results=api_max_results,
		)

		if resp is None or resp.data is None:
			return pd.DataFrame()

		# Build user lookup from includes
		user_lookup = {}
		if resp.includes and "users" in resp.includes:
			for u in resp.includes["users"]:
				user_lookup[getattr(u, "id", None)] = {
					"username": getattr(u, "username", None),
					"name": getattr(u, "name", None),
				}

		rows: List[dict] = []
		for tweet in list(resp.data)[: int(max_tweets)]:
			user_info = user_lookup.get(getattr(tweet, "author_id", None), {})
			rows.append(
				{
					"id": str(tweet.id),
					"date": pd.to_datetime(tweet.created_at),
					"content": tweet.text,
					"username": user_info.get("username"),
					"displayname": user_info.get("name"),
					"replyCount": tweet.public_metrics.get("reply_count", 0),
					"retweetCount": tweet.public_metrics.get("retweet_count", 0),
					"likeCount": tweet.public_metrics.get("like_count", 0),
					"quoteCount": tweet.public_metrics.get("quote_count", 0),
					"lang": tweet.lang,
					"sourceLabel": None,
					"url": f"https://x.com/{user_info.get('username')}/status/{tweet.id}" if user_info.get("username") else f"https://x.com/i/web/status/{tweet.id}",
				}
			)

		df = pd.DataFrame(rows)
		if not df.empty:
			df = df.sort_values("date").reset_index(drop=True)
		return df

	except tweepy.TooManyRequests as e:
		reset_hint = ""
		try:
			resp = getattr(e, "response", None)
			if resp is not None and hasattr(resp, "headers"):
				reset_ts = resp.headers.get("x-rate-limit-reset")
				if reset_ts is not None:
					reset_ts = int(reset_ts)
					seconds_left = max(0, reset_ts - int(time.time()))
					reset_at = dt.datetime.utcfromtimestamp(reset_ts).strftime("%H:%M:%S UTC")
					reset_hint = f" Retry after ~{seconds_left}s (resets at {reset_at})."
		except Exception:
			pass
		raise RuntimeError("Rate limit exceeded." + reset_hint)
	except tweepy.Unauthorized:
		raise RuntimeError("Invalid Twitter API credentials. Please check your bearer token.")
	except Exception as e:
		raise RuntimeError(f"Error fetching tweets: {str(e)}")
