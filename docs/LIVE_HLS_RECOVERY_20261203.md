# Live playback reliability — 2026-12-03

Runtime evidence: repeated upstream HLS segment-open failures and skipped audio/video
segments, followed by timestamp gaps and full shared-session recovery. The configured
20-second delay was previously only a startup timer. This patch adds bounded HLS
segment/protocol retries, nominal 180-second local retention, atomic segment publication,
media-time buffering at startup and native MPV cache rebuffering, drift telemetry and
bounded recovery, and preservation of the last verified source position when an anchor
is invalidated. Cancellation during FFmpeg startup is treated as normal shutdown.

A permanently missing segment cannot be repaired by buffering. In that case recovery
still opens a fresh shared HLS generation (the saved source position is a logical
subtitle timeline position, not an upstream seek on a live URL). No independent audio
restart or invented media is used. ASR/VAD/MT and VOD behavior are not intentionally
changed. Real Windows playback, actual FFmpeg option support and long-running network
fault behavior require runtime verification. Cache retention is segment-count based;
duration is approximate and disk usage depends on bitrate. 
