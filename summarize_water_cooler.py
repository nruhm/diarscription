"""
Summarize #water-cooler Slack messages from 8am to now using Claude.

Required environment variables:
  SLACK_BOT_TOKEN  - Slack bot OAuth token (xoxb-...)
  ANTHROPIC_API_KEY - Anthropic API key (optional if using default auth)

Usage:
  python summarize_water_cooler.py
"""

import os
import datetime
import zoneinfo
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
import anthropic


def get_channel_id(client: WebClient, channel_name: str) -> str:
    """Return the channel ID for a given channel name."""
    cursor = None
    while True:
        response = client.conversations_list(
            types="public_channel,private_channel",
            exclude_archived=True,
            limit=200,
            cursor=cursor,
        )
        for channel in response["channels"]:
            if channel["name"] == channel_name:
                return channel["id"]
        cursor = response.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            break
    raise ValueError(f"Channel #{channel_name} not found. Make sure the bot is a member.")


def fetch_messages(client: WebClient, channel_id: str, oldest: float, latest: float) -> list[dict]:
    """Fetch all messages in a channel between oldest and latest (Unix timestamps)."""
    messages = []
    cursor = None
    while True:
        response = client.conversations_history(
            channel=channel_id,
            oldest=str(oldest),
            latest=str(latest),
            limit=200,
            cursor=cursor,
        )
        messages.extend(response["messages"])
        cursor = response.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            break
    # conversations_history returns newest-first; reverse for chronological order
    messages.reverse()
    return messages


def resolve_usernames(client: WebClient, messages: list[dict]) -> list[dict]:
    """Replace user IDs with display names in messages."""
    user_cache: dict[str, str] = {}

    def get_name(user_id: str) -> str:
        if user_id not in user_cache:
            try:
                info = client.users_info(user=user_id)
                profile = info["user"]["profile"]
                user_cache[user_id] = (
                    profile.get("display_name")
                    or profile.get("real_name")
                    or user_id
                )
            except SlackApiError:
                user_cache[user_id] = user_id
        return user_cache[user_id]

    enriched = []
    for msg in messages:
        if msg.get("type") != "message" or msg.get("subtype"):
            continue
        user_id = msg.get("user", "unknown")
        enriched.append({
            "user": get_name(user_id),
            "text": msg.get("text", ""),
            "ts": msg.get("ts", ""),
        })
    return enriched


def format_transcript(messages: list[dict]) -> str:
    """Convert messages to a plain-text transcript."""
    lines = []
    for msg in messages:
        ts = float(msg["ts"])
        time_str = datetime.datetime.fromtimestamp(ts).strftime("%I:%M %p")
        lines.append(f"[{time_str}] {msg['user']}: {msg['text']}")
    return "\n".join(lines)


def summarize_with_claude(transcript: str, channel: str, start_time: str, end_time: str) -> str:
    """Call Claude to summarize the transcript and append a start/end sentence."""
    client = anthropic.Anthropic()

    system = (
        "You are a helpful assistant that summarizes Slack channel conversations. "
        "Write concise, friendly summaries that capture the key topics, decisions, "
        "and mood of the conversation. Use bullet points for topics if there are several."
    )

    user_prompt = (
        f"Please summarize the following #{channel} conversation that took place "
        f"from {start_time} to {end_time} today.\n\n"
        f"Transcript:\n{transcript}\n\n"
        f"After the summary, add a single sentence on its own line that says where "
        f"the conversation started (the first topic or message) and where it ended "
        f"(the last topic or message)."
    )

    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user_prompt}],
    )

    return response.content[0].text


def main() -> None:
    slack_token = os.environ.get("SLACK_BOT_TOKEN")
    if not slack_token:
        raise EnvironmentError("SLACK_BOT_TOKEN environment variable is not set.")

    # Determine the 8am–now window in local time
    now = datetime.datetime.now()
    start_of_window = now.replace(hour=8, minute=0, second=0, microsecond=0)
    oldest_ts = start_of_window.timestamp()
    latest_ts = now.timestamp()

    start_str = start_of_window.strftime("8:00 AM")
    end_str = now.strftime("%I:%M %p").lstrip("0")

    channel_name = "water-cooler"

    slack = WebClient(token=slack_token)

    print(f"Looking up #{channel_name}...")
    channel_id = get_channel_id(slack, channel_name)

    print(f"Fetching messages from {start_str} to {end_str}...")
    raw_messages = fetch_messages(slack, channel_id, oldest_ts, latest_ts)

    if not raw_messages:
        print(f"No messages found in #{channel_name} between {start_str} and {end_str}.")
        return

    print(f"Found {len(raw_messages)} messages. Resolving usernames...")
    messages = resolve_usernames(slack, raw_messages)

    transcript = format_transcript(messages)

    print("Summarizing with Claude...\n")
    summary = summarize_with_claude(transcript, channel_name, start_str, end_str)

    print(f"#water-cooler summary ({start_str} – {end_str})")
    print("=" * 60)
    print(summary)


if __name__ == "__main__":
    main()
