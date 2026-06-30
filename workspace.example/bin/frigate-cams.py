import sys, json
d = json.load(sys.stdin)
cams = d.get("cameras", {})
down = [n for n, c in cams.items() if c.get("camera_fps", 0) < 0.5]
print(f"{len(cams)} cameras, {len(cams) - len(down)} online")
if down:
    for n in down:
        print(f"  DOWN: {n}")
else:
    print("  All cameras online")
