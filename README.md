# lwp — live wallpapers for macOS

Plays a looping video, or draws a Metal fragment shader, as the desktop background
on every screen. No app, no dock icon: a borderless window at desktop level, one per
display, joining all spaces.

```sh
lwp set ~/Documents/livewalls/blackhole.mp4   # video
lwp set-builtin stark                          # shader
lwp status
lwp stop
lwp autostart-on                               # replay the last one at login
```

## Video wallpapers

`lwp set <file>` loops any video AVFoundation can decode, using two `AVQueuePlayer`
items so the loop has no seam. Hardware decode, ~3% CPU.

## Shader wallpapers

`lwp set-builtin <name>` or `lwp set-shader <file.metal>` replaces the player with a
`CAMetalLayer` and renders a fragment shader 30 times a second, at one pixel per
point (`LWP_SHADER_FPS` and `LWP_SHADER_SCALE` change that). Nothing is stored:
the picture is computed. `lwp shader-check --builtin <name> --size 1470x956
--bench 120` reports how much GPU time a frame costs.

Built-ins: `plasma`, `aurora`, `rings`, `stark` (a workshop hologram: a light-grid
floor, a gyroscope of rings around a hex core, data panels and signal tears),
`arcane` (an astrolabe sigil: rune rings turning against each other round a
heptagram, tumbling gyroscope hoops with moons riding them, a heart that sends
pulses through the rings, ley lines carrying comets in from the sky), `neon` (a synthwave city: striped sun, skyline, grid floor,
VHS tracking), `eclipse-classic` (totality: a black moon in a blazing, turning corona
throwing shafts of light across the sky and now and then a billowing coronal
mass ejection, a diamond ring with lens streak and flare ghosts, shadow bands
rippling through the sunset round the horizon, a constellation, planets
trailing light on their orbits, shooting stars), `eclipse`, also called `solar-slate` (the Eclipse theme's panels as a sky: tablets of slate glass at three
depths above the curve of a dark planet, tilted, casting shadows away from a
low crescent sun, bitten by crescents and edged in moonlight warming to gold;
behind the glass, faint panel contents — lists with toggles, calendars with
today ringed, players with an eclipse for cover art; every 10 s Baily's beads
and the diamond ring flash at the crescent's tips and a ring of sunlight rolls
out, washing each slate gold; corona streamers, flare ghosts, falling stars), `abyss` (the deep sea: light shafts swaying
down, caustics on the floor, glowing jellyfish drifting up, plankton and bubbles),
`forge` (a river of lava crusting into plates that split along white-hot seams,
a volcano on the skyline whose caldera erupts every 14 s, a red-lit plume and
smoke, embers lifting and ash falling, heat shimmer; the pointer is a blast of
heat on the crust), `frost` (the polar night: aurora curtains folding green
and pink over two ranges of sharp icy peaks, a frozen lake holding their light,
crazed with cracks and glinting, snow at three depths, frost feathered into
the corners that the pointer warms away), `phosphor` (the whole desktop as a
green-screen tube: bulging scanlined glass, a vector landscape with a grid
floor and a turning wireframe planet, a radar sweep lighting blips, an
oscilloscope's Lissajous knot, a hex dump streaming up in a 3×5 font; the
pointer is a light pen), `sakura` (a night garden: a great moon over misty
hills, a cherry tree heavy with blossom lit on its moonward side, a pond with
the moon in broken ripples and paper lanterns drifting with their reflections,
petals tumbling on a breeze that gusts every 20 s and swirl off the pointer,
fireflies), `tempest` (a thunderstorm at sea: rolling cloud lit from inside,
a forking bolt every 6.5 s drawn toward the pointer with a two- and
three-pulse flash, a heaving sea catching it, a lighthouse sweeping its beam
through slanting rain).

The pointer arrives in `u.mouse` in pixels from the bottom left; divide by
`u.resolution` for a 0…1 position.

A running shader wallpaper publishes its clock in `/tmp/lwp/clock` as
`<unix seconds at time zero> <name> <pid>` (one clock for every display), so
another program can work out what is on screen at any moment. It also watches
`/tmp/lwp/pull` — `<layer> <cell x> <cell y> <hide at> <show at>`, in the
shader's time — and hands it to the shader as `u.pullLayer`, `u.pullCell`,
`u.pullHide` and `u.pullShow`; the `eclipse` shader fades that slate out of the
sky between the two times. kshell uses this to pull a slate forward into a
menu. `LWP_PULL="…"` does the same for `shader-check`.

A shader file only has to define the fragment stage — lwp supplies the vertex
shader, the `VOut` struct and the uniforms:

```metal
fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 p = (in.uv - 0.5) * float2(u.resolution.x / max(u.resolution.y, 1.0), 1.0);
    float r = length(p);
    return float4(float3(0.1, 0.6, 0.9) * exp(-r * 3.0), 1.0);
}
```

```metal
struct Uniforms {
    float2 resolution;   // drawable size in pixels
    float  time;         // seconds since the wallpaper started
    float  frame;        // frame counter
    float2 mouse;        // the pointer, in pixels from the bottom left (eased)
};
```

`set-shader` compiles the shader *before* it stops whatever is playing, so a broken
file cannot leave you with a black desktop.

## Talking to other programs

A running shader wallpaper publishes its clock and takes two requests, each a
one-line file it re-reads when it changes:

- `/tmp/lwp/clock` — `<unix seconds at time zero> <name> <pid> cover`, so a
  program can work out what is on screen at any moment. `cover` says the
  wallpaper answers cover requests.
- `/tmp/lwp/pull` — `<layer> <cell x> <cell y> <hide at> <show at>`: lift one of
  the Eclipse sky's slates out of the picture for a while (kshell flies a copy
  of it forward as a menu).
- `/tmp/lwp/cover` — `<seq> <level> <matte> <until> <x> <y>`: raise the
  wallpaper over the windows of the display whose frame starts at `x y` (AppKit
  points) to window level `level`, until unix time `until` at the latest, with
  a flat backdrop where it was (`matte` 0 none, 1 black, 2 white). `level 0`
  puts it back. lwp writes `<seq>` to `/tmp/lwp/cover-ack` once it has. kshell
  uses this to slide windows over a wallpaper that keeps moving while it
  switches workspaces underneath, and the black and white backdrops to separate
  translucent windows from what is behind them.

## Checking a shader from a terminal

```sh
lwp shader-check --builtin stark
lwp shader-check ~/wall.metal --size 240x240 --ascii
lwp shader-check --builtin stark --size 2940x1912 --time 22 --out still.bmp  # save a frame
lwp shader-check ~/wall.metal --mouse 0.1,0.9 --out still.bmp   # pointer top left
```

`shader-check` renders one frame offscreen, reads the pixels back and reports
mean/min/max RGB — enough to tell "it compiles and produces light" from "it
compiled and produced black". `--ascii` prints a coarse luminance map so the
composition can be judged without a screenshot.

## State

    /tmp/lwp/pid              worker pid
    /tmp/lwp/clock, pull, cover, cover-ack   see "Talking to other programs"
    /tmp/lwp/current_video.txt   what is playing
    /tmp/lwp/lwp.log          worker stderr
    ~/.lwp/config.json        last wallpaper + kind, replayed by autostart
