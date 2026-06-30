import sys, json
events = json.load(sys.stdin)
print(f"{len(events)} events in last 10h")
cameras = {}
for e in events:
    cameras[e["camera"]] = cameras.get(e["camera"], 0) + 1
for cam, count in sorted(cameras.items()):
    print(f"  {cam}: {count} events")
