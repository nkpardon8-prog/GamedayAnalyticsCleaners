#!/usr/bin/env python3
"""
Twitter/X Dunkin' Dataset Cleaning Script
==========================================
Cleans ~312k rows of Twitter data through a 12-step pipeline.

Input:  /Users/nicholaspardon/Desktop/final_dataset_2025_for_release_CSV.csv
Output: /Users/nicholaspardon/Desktop/final_dataset_2025_for_release_cleaned.csv

Dependencies: pip install pandas emoji
"""

import ast
import html
import re
import time

import emoji
import pandas as pd

INPUT_PATH = "/Users/nicholaspardon/Desktop/final_dataset_2025_for_release_CSV.csv"
OUTPUT_PATH = "/Users/nicholaspardon/Desktop/final_dataset_2025_for_release_cleaned.csv"

start_time = time.time()


# =============================================================================
# STEP 1: Load and Initial Type Safety
# =============================================================================
print("=" * 60)
print("STEP 1: Loading dataset...")
print("=" * 60)

ID_COLS = {
    "id": str,
    "author_id": str,
    "conversation_id": str,
    "in_reply_to_user_id": str,
    "edit_history_tweet_ids": str,
    "attachments.media_source_tweet_id": str,
}

for enc in ("utf-8", "utf-8-sig", "latin-1"):
    try:
        df = pd.read_csv(
            INPUT_PATH,
            skiprows=1,          # skip title row
            dtype=ID_COLS,
            parse_dates=["created_at"],
            encoding=enc,
            low_memory=False,
        )
        print(f"  Loaded with encoding: {enc}")
        break
    except (UnicodeDecodeError, UnicodeError):
        continue

original_row_count = len(df)
original_col_count = len(df.columns)
print(f"  Rows: {original_row_count:,}")
print(f"  Columns: {original_col_count}")
print(f"  Columns: {list(df.columns)}")


# =============================================================================
# STEP 2: Exact Deduplication
# =============================================================================
print("\n" + "=" * 60)
print("STEP 2: Exact deduplication on tweet ID...")
print("=" * 60)

before = len(df)
df = df.drop_duplicates(subset="id", keep="first")
dupes_removed = before - len(df)
print(f"  Rows removed: {dupes_removed:,}")
print(f"  Rows remaining: {len(df):,}")


# =============================================================================
# STEP 3: Near-Duplicate Text Detection
# =============================================================================
print("\n" + "=" * 60)
print("STEP 3: Flagging near-duplicate text (copypasta)...")
print("=" * 60)

text_counts = df["text"].map(df["text"].value_counts())
df["is_possible_copypasta"] = (text_counts > 1) & df["text"].notna()
copypasta_count = df["is_possible_copypasta"].sum()
print(f"  Tweets flagged as possible copypasta: {copypasta_count:,}")


# =============================================================================
# STEP 4: Retweet Flagging
# =============================================================================
print("\n" + "=" * 60)
print("STEP 4: Flagging retweets...")
print("=" * 60)

starts_rt = df["text"].fillna("").str.startswith("RT @")
has_retweeted_ref = df["referenced_tweets"].fillna("").str.contains("'type': 'retweeted'", regex=False)
df["is_retweet"] = starts_rt | has_retweeted_ref
retweet_count = df["is_retweet"].sum()
print(f"  Retweets flagged: {retweet_count:,}")


# =============================================================================
# STEP 5: Spam and Bot Filtering
# =============================================================================
print("\n" + "=" * 60)
print("STEP 5: Flagging spam/bot tweets...")
print("=" * 60)

SPAM_KEYWORDS = re.compile(
    r"onlyfans|leaked|nudes|promo", re.IGNORECASE
)

text_filled = df["text"].fillna("")

# Count hashtags
hashtag_counts = text_filled.str.count("#")

# Text-to-hashtag ratio: estimate hashtag character length vs total text length
def hashtag_char_ratio(text):
    if not text:
        return 0.0
    hashtags = re.findall(r"#\S+", text)
    hashtag_chars = sum(len(h) for h in hashtags)
    return hashtag_chars / len(text) if len(text) > 0 else 0.0

hashtag_ratio = text_filled.apply(hashtag_char_ratio)

# Spam keywords in name/username
name_spam = df["name"].fillna("").str.contains(SPAM_KEYWORDS)
username_spam = df["username"].fillna("").str.contains(SPAM_KEYWORDS)

df["is_spam"] = (
    (hashtag_counts >= 10) |
    (hashtag_ratio > 0.5) |
    name_spam |
    username_spam
)
spam_count = df["is_spam"].sum()
print(f"  Spam/bot tweets flagged: {spam_count:,}")


# =============================================================================
# STEP 6: Text Cleaning
# =============================================================================
print("\n" + "=" * 60)
print("STEP 6: Cleaning tweet text...")
print("=" * 60)

TCO_PATTERN = re.compile(r"https?://t\.co/[A-Za-z0-9]+")
MULTI_WHITESPACE = re.compile(r"[ \t\n\r]+")

def clean_text(text):
    if pd.isna(text):
        return text
    t = str(text)
    # Strip outer quotes
    if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
        t = t[1:-1]
    # Decode HTML entities
    t = html.unescape(t)
    # Remove t.co URLs
    t = TCO_PATTERN.sub("", t)
    # Normalize whitespace
    t = MULTI_WHITESPACE.sub(" ", t).strip()
    return t

df["text_clean"] = df["text"].apply(clean_text)

# Emoji extraction
print("  Extracting emojis...")

def extract_emojis(text):
    if pd.isna(text) or not text:
        return []
    return [item["emoji"] for item in emoji.emoji_list(str(text))]

def strip_emojis(text):
    if pd.isna(text) or not text:
        return text
    return emoji.replace_emoji(str(text), replace="")

df["emoji_list"] = df["text_clean"].apply(extract_emojis)
df["emoji_count"] = df["emoji_list"].apply(len)
df["text_no_emoji"] = df["text_clean"].apply(strip_emojis)

print(f"  Tweets with emojis: {(df['emoji_count'] > 0).sum():,}")
print(f"  Total emojis found: {df['emoji_count'].sum():,}")


# =============================================================================
# STEP 6b: Emoji Cleanup in User Metadata
# =============================================================================
print("\n" + "=" * 60)
print("STEP 6b: Cleaning emojis from user metadata...")
print("=" * 60)

def clean_name(name):
    if pd.isna(name) or not name:
        return name
    cleaned = emoji.replace_emoji(str(name), replace="")
    cleaned = MULTI_WHITESPACE.sub(" ", cleaned).strip()
    return cleaned

df["name_clean"] = df["name"].apply(clean_name)
df["username_clean"] = df["username"].apply(clean_name)
print("  Created name_clean and username_clean columns.")


# =============================================================================
# STEP 7: Location Data Cleanup
# =============================================================================
print("\n" + "=" * 60)
print("STEP 7: Cleaning location data...")
print("=" * 60)

JOKE_PATTERNS = re.compile(
    r"\b(everywhere|earth|universe|hell|heaven|behind you|your mom|"
    r"your house|your heart|nowhere|the moon|the sun|hogwarts|"
    r"wakanda|narnia|mordor|gotham|bikini bottom|the void|"
    r"in your dreams|under your bed|in your head|idk|"
    r"a galaxy far|nunya|wouldn.t you like to know)\b",
    re.IGNORECASE,
)

def clean_location(loc):
    if pd.isna(loc):
        return loc
    loc = str(loc).strip()
    loc = MULTI_WHITESPACE.sub(" ", loc)
    # Too short
    if len(loc) < 2:
        return None
    # Entirely emojis (after stripping emojis, nothing left)
    stripped = emoji.replace_emoji(loc, replace="").strip()
    if not stripped:
        return None
    # Joke/meme locations
    if JOKE_PATTERNS.search(loc):
        return None
    return loc

df["location_clean"] = df["location"].apply(clean_location)
nulled_locs = df["location"].notna().sum() - df["location_clean"].notna().sum()
print(f"  Locations nulled out (non-places): {nulled_locs:,}")


# =============================================================================
# STEP 8: Nested Column Parsing
# =============================================================================
print("\n" + "=" * 60)
print("STEP 8: Parsing nested columns...")
print("=" * 60)

def safe_literal_eval(val):
    if pd.isna(val) or val == "":
        return None
    try:
        return ast.literal_eval(str(val))
    except (ValueError, SyntaxError):
        return None

# --- entities.mentions → mention_count ---
print("  Parsing entities.mentions...")
parsed_mentions = df["entities.mentions"].apply(safe_literal_eval)
df["mention_count"] = parsed_mentions.apply(lambda x: len(x) if isinstance(x, list) else 0)

# --- entities.hashtags → hashtag_count, hashtags_list ---
print("  Parsing entities.hashtags...")
parsed_hashtags = df["entities.hashtags"].apply(safe_literal_eval)
df["hashtags_list"] = parsed_hashtags.apply(
    lambda x: [item.get("tag", "") for item in x] if isinstance(x, list) else []
)
df["hashtag_count"] = df["hashtags_list"].apply(len)

# --- entities.urls → url_count ---
print("  Parsing entities.urls...")
parsed_urls = df["entities.urls"].apply(safe_literal_eval)
df["url_count"] = parsed_urls.apply(lambda x: len(x) if isinstance(x, list) else 0)

# --- entities.annotations → annotation_count ---
print("  Parsing entities.annotations...")
parsed_annotations = df["entities.annotations"].apply(safe_literal_eval)
df["annotation_count"] = parsed_annotations.apply(lambda x: len(x) if isinstance(x, list) else 0)

# --- referenced_tweets → tweet_type ---
print("  Parsing referenced_tweets → tweet_type...")
def get_tweet_type(val):
    parsed = safe_literal_eval(val) if isinstance(val, str) else val
    if not isinstance(parsed, list) or len(parsed) == 0:
        return "original"
    types = {item.get("type", "") for item in parsed if isinstance(item, dict)}
    if "retweeted" in types:
        return "retweet"
    if "quoted" in types:
        return "quote"
    if "replied_to" in types:
        return "reply"
    return "original"

df["tweet_type"] = df["referenced_tweets"].apply(get_tweet_type)
print(f"  Tweet type distribution:\n{df['tweet_type'].value_counts().to_string()}")

# --- attachments.media_keys → has_media, media_count ---
print("  Parsing attachments.media_keys...")
parsed_media = df["attachments.media_keys"].apply(safe_literal_eval)
df["media_count"] = parsed_media.apply(lambda x: len(x) if isinstance(x, list) else 0)
df["has_media"] = df["media_count"] > 0
print(f"  Tweets with media: {df['has_media'].sum():,}")


# =============================================================================
# STEP 9: Boolean and Numeric Type Cleanup
# =============================================================================
print("\n" + "=" * 60)
print("STEP 9: Fixing boolean and numeric types...")
print("=" * 60)

# possibly_sensitive → boolean
df["possibly_sensitive"] = df["possibly_sensitive"].map(
    {"TRUE": True, "FALSE": False, "True": True, "False": False, True: True, False: False}
)

# public_metrics columns → integer
metric_cols = [c for c in df.columns if c.startswith("public_metrics.")]
for col in metric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    print(f"  {col} → int")

# edit_controls.is_edit_eligible → boolean
if "edit_controls.is_edit_eligible" in df.columns:
    df["edit_controls.is_edit_eligible"] = df["edit_controls.is_edit_eligible"].map(
        {"TRUE": True, "FALSE": False, "True": True, "False": False, True: True, False: False}
    )
    print("  edit_controls.is_edit_eligible → bool")

# edit_controls.edits_remaining → integer
if "edit_controls.edits_remaining" in df.columns:
    df["edit_controls.edits_remaining"] = (
        pd.to_numeric(df["edit_controls.edits_remaining"], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    print("  edit_controls.edits_remaining → int")


# =============================================================================
# STEP 10: Drop Low-Value Columns
# =============================================================================
print("\n" + "=" * 60)
print("STEP 10: Dropping low-value columns...")
print("=" * 60)

# Check fill rates
fill_rates = {}
for col in df.columns:
    non_null = df[col].notna()
    # Also count empty strings as empty
    if df[col].dtype == object:
        non_empty = non_null & (df[col].astype(str).str.strip() != "")
        fill_rates[col] = non_empty.sum() / len(df)
    else:
        fill_rates[col] = non_null.sum() / len(df)

cols_to_drop_auto = [col for col, rate in fill_rates.items() if rate < 0.03]
# Always drop these regardless of fill rate
always_drop = ["edit_controls.editable_until", "edit_history_tweet_ids"]
for col in always_drop:
    if col in df.columns and col not in cols_to_drop_auto:
        cols_to_drop_auto.append(col)

print("  Columns dropped (>97% empty or specified):")
for col in cols_to_drop_auto:
    pct = fill_rates.get(col, 0) * 100
    print(f"    {col}: {pct:.1f}% filled")

df = df.drop(columns=[c for c in cols_to_drop_auto if c in df.columns], errors="ignore")
print(f"  Columns remaining: {len(df.columns)}")


# =============================================================================
# STEP 11: Reply Context Column
# =============================================================================
print("\n" + "=" * 60)
print("STEP 11: Adding reply context column...")
print("=" * 60)

df["is_reply"] = df["in_reply_to_user_id"].notna()
reply_count = df["is_reply"].sum()
print(f"  Replies flagged: {reply_count:,}")


# =============================================================================
# STEP 12: Final Validation and Output
# =============================================================================
print("\n" + "=" * 60)
print("STEP 12: Validation and output...")
print("=" * 60)

print("\n--- CLEANING SUMMARY ---")
print(f"  Original rows:        {original_row_count:,}")
print(f"  Final rows:           {len(df):,}")
print(f"  Rows deduplicated:    {dupes_removed:,}")
print(f"  Original columns:     {original_col_count}")
print(f"  Columns dropped:      {len(cols_to_drop_auto)}")
print(f"  Final columns:        {len(df.columns)}")
print(f"  Spam flagged:         {spam_count:,}")
print(f"  Retweets flagged:     {retweet_count:,}")
print(f"  Copypasta flagged:    {copypasta_count:,}")
print(f"  Replies:              {reply_count:,}")

print("\n--- COLUMN DTYPES ---")
for col in df.columns:
    print(f"  {col}: {df[col].dtype}")

print("\n--- NULL PERCENTAGES ---")
for col in df.columns:
    null_pct = df[col].isna().sum() / len(df) * 100
    print(f"  {col}: {null_pct:.1f}%")

# Write output
print(f"\nWriting cleaned dataset to: {OUTPUT_PATH}")
df.to_csv(OUTPUT_PATH, index=False)
print(f"  Output file written successfully.")

elapsed = time.time() - start_time
print(f"\nTotal execution time: {elapsed:.1f} seconds")
print("Done.")
