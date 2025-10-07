import hashlib
import os
import time
from typing import Optional

import pandas as pd

CACHE_DIR = os.path.join(os.getcwd(), "cache")
DEFAULT_TTL_SECONDS = 15 * 60  # 15 minutes


def _safe_mkdir(path: str) -> None:
	if not os.path.isdir(path):
		os.makedirs(path, exist_ok=True)


def _key_for(query: str, start: Optional[str], end: Optional[str], lang: Optional[str]) -> str:
	raw = f"{query}|{start}|{end}|{lang}"
	return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_cache(query: str, start_iso: Optional[str], end_iso: Optional[str], lang: Optional[str], ttl_seconds: int = DEFAULT_TTL_SECONDS) -> Optional[pd.DataFrame]:
	"""Return cached dataframe if exists and not expired."""
	_safe_mkdir(CACHE_DIR)
	key = _key_for(query, start_iso, end_iso, lang)
	path = os.path.join(CACHE_DIR, f"{key}.parquet")
	meta_path = os.path.join(CACHE_DIR, f"{key}.meta")
	if not os.path.isfile(path) or not os.path.isfile(meta_path):
		return None
	try:
		with open(meta_path, "r", encoding="utf-8") as f:
			ts = int(f.read().strip())
		if int(time.time()) - ts > ttl_seconds:
			return None
		df = pd.read_parquet(path)
		return df
	except Exception:
		return None


def write_cache(df: pd.DataFrame, query: str, start_iso: Optional[str], end_iso: Optional[str], lang: Optional[str]) -> None:
	"""Write dataframe to cache with metadata timestamp. Deduplicate by id."""
	if df is None or df.empty:
		return
	_safe_mkdir(CACHE_DIR)
	key = _key_for(query, start_iso, end_iso, lang)
	path = os.path.join(CACHE_DIR, f"{key}.parquet")
	meta_path = os.path.join(CACHE_DIR, f"{key}.meta")
	try:
		if "id" in df.columns:
			df = df.drop_duplicates(subset=["id"])  # dedupe
		df.to_parquet(path, index=False)
		with open(meta_path, "w", encoding="utf-8") as f:
			f.write(str(int(time.time())))
	except Exception:
		# best-effort cache
		pass
