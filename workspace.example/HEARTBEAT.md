# Heartbeat

Tasks are grouped by frequency. Each task is a checklist item.
The heartbeat worker evaluates each task and only reports when something needs attention.
Stay silent when everything is healthy. Base every report strictly on actual tool
output — if a check could not be run, say so plainly; never guess or assume a result.

## Every 30 minutes

- Check Home Assistant is reachable: use the `probe_url` tool on `http://homeassistant:8123/manifest.json`. `reachable: true` (status 200) means it is up. Only alert if probe_url returns `reachable: false` or an error.
- Check Odin LLM is responding: use the `probe_url` tool on `http://odin:30123/v1/models`. `reachable: true` means it is up. Only alert if probe_url returns `reachable: false` or an error.

## Every hour

- Check Frigate NVR is up and every camera stream is online. First confirm Frigate is reachable with the `probe_url` tool on `http://media-host:5000/`. If reachable, get per-camera status via the shell tool by running this command EXACTLY as written (do not rewrite it): `curl -s --max-time 5 http://media-host:5000/api/stats | python3 /home/user/.config/muninn/workspace/bin/frigate-cams.py` Note: `detection_fps` being 0 is NORMAL when there is no motion — Frigate only runs the detector on motion events. Only flag a camera when its `camera_fps` is 0 (the stream itself is down). A camera that recently reconnected may read low for a single sample — do not alert on a single low reading.

## Daily at 7

- Get today's weather forecast for Toronto and summarize it briefly
- Summarize overnight Frigate activity (last 10 hours) via the shell tool by running this command EXACTLY as written (do not rewrite it): `curl -s --max-time 5 "http://media-host:5000/api/events?limit=20&after=$(date -d '10 hours ago' +%s)" | python3 /home/user/.config/muninn/workspace/bin/frigate-events.py`
