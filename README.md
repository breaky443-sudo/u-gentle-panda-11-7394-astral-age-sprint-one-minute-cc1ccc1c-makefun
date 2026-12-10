# Astral Age Sprint: One Minute of Star Magic

[![make.fun](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/breaky443-sudo/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c-makefun/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/breaky443-sudo/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c-makefun/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A 56-second vertical (1080x1920) pilot for an 80s New Age space-magic fantasy series — entered in the [Astral Age Sprint: One Minute of Star Magic](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c) bounty on make.fun. Made entirely by its own program: every frame is drawn procedurally (numpy + PIL) and every sound is synthesized (numpy).

## The video

Eight shots, one per keyframe slot, following a hooded traveller:

1. **Traveller under the nebula** — "ASTRAL AGE / A ONE-MINUTE PILOT"
2. **Chrome monolith** — a banded chrome obelisk with floating shards
3. **Rune circle igniting** — twelve rune glyphs light one by one, a beam rises
4. **Crystal field** — the traveller walks through glowing crystals
5. **Star gate** — a swirling nebula portal ringed in gold
6. **Nebula sea** — the traveller on a floating rock island
7. **Planet rise** — a banded giant rises behind the traveller
8. **Dawn return** — the traveller faces the sunrise: "THE JOURNEY BEGINS"

The traveller appears in the first shot and returns in the last (bookends).

## Files

- `video.mp4` — the entry video (H.264 + AAC, 1080x1920, 56 s)
- `keyframes.jpg` — the judge's 8-still sheet, made from `video.mp4` with
  the kit's exact ffprobe/ffmpeg commands (1004x886)
- `main.py` — stdlib-only entrypoint: copies `keyframes.jpg` to
  `$MAKEFUN_OUTPUT_DIR/entry.png` and prints that path
- `tools/make_video.py` — the program that made the video: renders all
  672 frames at 12 fps, synthesizes the synth-pad soundtrack, encodes
  with ffmpeg

## Regenerating

```sh
python3 tools/make_video.py frames video.mp4 audio.wav
```

Requires Python 3 with PIL + numpy, and ffmpeg/ffprobe. No network, no
borrowed assets: all visuals and audio are synthesized by this code.

## License

MIT — see `LICENSE`.
