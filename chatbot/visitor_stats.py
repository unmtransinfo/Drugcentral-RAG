"""Daily unique visitors and questions from the anonymous visitor log.

    docker exec ec2-api-1 python -m chatbot.visitor_stats            # last 14 days, Mountain time
    docker exec ec2-api-1 python -m chatbot.visitor_stats --days 1 --tz UTC
"""
import argparse
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


def daily(lines, tz, days, now=None):
    now = now or datetime.now(tz)
    first = (now - timedelta(days=days - 1)).date()
    stats = defaultdict(lambda: {"visitors": set(), "questions": 0, "limited": 0, "unidentified": 0})
    for line in lines:
        try:
            record = json.loads(line)
            day = datetime.fromisoformat(record["ts"]).astimezone(tz).date()
        except (ValueError, KeyError, TypeError):
            continue
        if day < first:
            continue
        row = stats[day]
        row["questions"] += 1
        if record.get("status") == 429:
            row["limited"] += 1
        if record.get("visitor"):
            row["visitors"].add(record["visitor"])
        else:
            row["unidentified"] += 1
    return {day: stats[day] for day in sorted(stats)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--tz", default="America/Denver")
    parser.add_argument("--path", default=os.getenv("VISITOR_LOG_PATH", "logs/visitors.jsonl"))
    args = parser.parse_args(argv)
    tz = ZoneInfo(args.tz)
    try:
        with open(args.path) as handle:
            rows = daily(handle, tz, args.days)
    except FileNotFoundError:
        print(f"No visitor log yet at {args.path}")
        return
    everyone = set()
    print(f"{'Date (' + args.tz + ')':<24}{'Visitors':>9}{'Questions':>11}{'Limited':>9}{'No ID':>7}")
    for day, row in rows.items():
        everyone |= row["visitors"]
        print(f"{day.isoformat():<24}{len(row['visitors']):>9}{row['questions']:>11}"
              f"{row['limited']:>9}{row['unidentified']:>7}")
    print(f"{'Unique over period':<24}{len(everyone):>9}{sum(r['questions'] for r in rows.values()):>11}")


if __name__ == "__main__":
    main()
