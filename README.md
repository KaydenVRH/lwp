# lwp — live wallpapers for macOS

![The eclipse shader: slates of glass in the sky, washed gold as a ring of sunlight rolls out](docs/media/eclipse.gif)

Plays a looping video, or draws a Metal shader, as the desktop on every
display. No app and no Dock icon: one borderless window per display at desktop
level, on every Space, behind your windows.

```sh
lwp set-builtin eclipse              # a shader sky
lwp set ~/Movies/loop.mp4            # a video
lwp status
lwp stop
lwp autostart-on                     # bring the last one back at login
```

lwp is the wallpaper half of [kshell](https://github.com/KaydenVRH/kshell): each
of kshell's ten themes has a shader here, and the two cooperate on things
neither could do alone. It works just as well on its own.

## Install

```sh
brew install kaydenvrh/tap/lwp
```

macOS 11 or later, Apple silicon or Intel. From source: `cargo build --release`.

## Commands

| | |
|---|---|
| `lwp set <video>` | Loop a video (anything AVFoundation plays: mp4, mov, m4v). |
| `lwp set-builtin <name>` | Run one of the built-in shaders. |
| `lwp set-shader <file.metal>` | Run your own shader. It's compiled *before* the current wallpaper stops, so a broken one can't leave you with a black desktop. |
| `lwp shaders` | List the built-ins. |
| `lwp stop` | Stop the wallpaper; the macOS one shows again. |
| `lwp status` | What's running. |
| `lwp autostart-on` / `autostart-off` / `autostart-status` | Replay the last wallpaper at login (a launch agent). |
| `lwp interactive` | A small terminal menu for all of the above. |
| `lwp shader-check …` | Render a shader offscreen to check it — see below. |

`--hide-icons` on `set` and `set-builtin` hides the desktop icons while the
wallpaper runs.

## Videos

A video loops with no seam (two `AVQueuePlayer` items), decoded in hardware —
about 3% CPU.

## Shaders

A shader wallpaper is drawn by the GPU every frame — nothing is stored, the
picture is computed. By default it renders 30 times a second at one pixel per
point; `LWP_SHADER_FPS` and `LWP_SHADER_SCALE=2` (full Retina) change that.
`lwp shader-check --builtin <name> --size 1470x956 --bench 120` reports what a
frame costs.

Frames are timed by the display, not a timer: each display's refreshes
(`CVDisplayLink`) say when a frame will be seen, the shader's clock reads that
moment, and the frame is presented at it — so at 30 fps on a 60 Hz panel every
frame stays up for exactly two refreshes, where a sleeping timer drifting
against the display showed a third of them for one or three. While nobody can
see the frames (the screen locked, the display asleep) it only looks in twice a
second. `LWP_PACE=1` writes how the last five seconds went to
`/tmp/lwp/pace-<display>` (`gaps_in_refreshes=2:150` is perfect);
`LWP_PACING=sleep` brings the old timer back to compare.

![All the built-in shaders](docs/media/shaders.jpg)

| Built-in | |
|---|---|
| `stark` | A workshop hologram: a light-grid floor, a gyroscope of rings round a hex core, data panels and signal tears. |
| `arcane` | An astrolabe sigil: rune rings turning against each other round a heptagram, gyroscope hoops with moons riding them, a heart pulsing through the rings, ley lines carrying comets in. It follows the pointer, and with kshell it answers the menus: a bolt to each one and a circle of runes behind it. |
| `neon` | A rain-soaked cyberpunk street: blade signs buzzing down both walls, strings of bulbs across it, a neon equaliser on the tower at its end (it plays kshell's music), the wet road mirroring it all. The old synthwave city is `neon-classic`. Variant: `neon-violet`. |
| `eclipse` (also `solar-slate`) | Slates of glass hung in a sky over a dark planet round a crescent sun, washed gold as rings of sunlight roll out every ten seconds; Baily's beads, the diamond ring, corona streamers, falling stars. |
| `eclipse-bloodmoon`, `eclipse-annular`, `eclipse-aurora`, `eclipse-binary` | Eclipse's other skies, the same slates: a blood moon in a lunar eclipse with the galaxy blazing; a ring of fire over a burning dusk; an eclipse over an ice world under rippling aurora; two suns, one eclipsed, one blue-white. Each is `eclipse` with its palette, sun, sky and planet swapped, so kshell pulls menus out of their slates the same way. |
| `eclipse-corona` | Totality close up, no slates: a black moon filling the sky's middle, the corona streaming and fluttering round it, polar plumes, rose prominences, two bright planets, a sunset glow all round the horizon, the music ringing the sun. |
| `eclipse-classic` | Totality: a black moon in a blazing turning corona, coronal mass ejections, the diamond ring, shadow bands round the horizon, planets trailing light. |
| `abyss` | The deep sea: light shafts swaying down, caustics on the floor, glowing jellyfish drifting up, plankton and bubbles. |
| `forge` | A river of lava crusting into plates that split along white-hot seams, a volcano erupting every 14 s, embers and ash. The pointer is a blast of heat on the crust. |
| `frost` | Aurora curtains over icy peaks, a frozen lake holding their light, snow at three depths, frost in the corners that the pointer warms away. |
| `phosphor` | The desktop as a green-screen tube: a vector landscape, a turning wireframe planet, a radar sweep, an oscilloscope, a hex dump. The pointer is a light pen. |
| `sakura` | A night garden: a great moon over misty hills, a cherry tree in blossom, a pond with drifting lanterns, petals on a breeze that swirl off the pointer, fireflies. |
| `tempest` | An electric storm at twilight over the sea: cloud lit cell by cell with heat lightning, bolts on two clocks drawn toward the pointer, current crawling along the cloud base, a rose afterglow on the horizon, a lighthouse sweeping through the rain. Variants: `tempest-supercell`, `tempest-firestorm`, `tempest-aurora`. |
| `obsidian` | A slab of knapped volcanic glass, face on: conchoidal flake scars rippled with rings, sharp ridges catching a slow wheeling light cold white, a lamp that follows the pointer, ember fissures breathing deep in the glass (and pulsing with the music), and a polish band sweeping across it now and then. |
| `solitude` | A slate dusk, all but still: layered ridges going back into valley haze under a dark sky, one faint ember glow low on the horizon where the sun has gone. It breathes over half a minute and nothing else moves. |
| `dusk` | The sky just after sunset over a still lake: plum-indigo overhead easing into a peach afterglow behind far mountains, a crescent moon with the old moon in its arms, the first stars and the faint band of the galaxy, ribbons of cloud catching the last light. A pine shore with a few lit windows, the lake giving it all back with a glittering column of moonlight, reeds at the near bank and fireflies over the water. The clouds drift, the stars twinkle, the water stirs, now and then a meteor falls. |
| `dusk-orbit` | The evening seen from orbit: a planet's night side filling the foot of the screen, its edge lit by a thin atmosphere running from lavender through rose into the peach of a sun just rising over it, rays fanning out; cities glittering on the dark ground, the galaxy's band, nebulae and a crescent moon above. Stars and cities twinkle, the sunrise breathes, a satellite crosses, meteors burn up in the air. Variants: `dusk-nebula` (a nebula of lavender and rose with a peach heart, dust lanes, spiked stars), `dusk-rings` (a ringed giant in plum, lavender and rose, its rings in front and behind, two moons). |
| `paper` | An ink-wash painting on cream paper: ranges of mountains in ink teal, darker at their wet edges, mist left bare between them, a rust sun soaked into the paper and three birds far off. Only the mist moves. |
| `moss` | A wooded valley in the evening mist: ridges of pines going back into fog under a green-grey sky, a terracotta glow at the far end, mist drifting between the ridges. |
| `plasma`, `aurora`, `rings` | Simpler studies. |

### Writing one

A shader only defines the fragment stage; lwp supplies the vertex stage, `VOut`
and the uniforms.

```metal
fragment float4 f_main(VOut in [[stage_in]], constant Uniforms &u [[buffer(0)]]) {
    float2 p = (in.uv - 0.5) * float2(u.resolution.x / max(u.resolution.y, 1.0), 1.0);
    return float4(float3(0.1, 0.6, 0.9) * exp(-length(p) * 3.0), 1.0);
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

Divide `u.mouse` by `u.resolution` for a 0–1 position. A display the pointer
isn't on gets a position off its frame.

### Checking one from a terminal

```sh
lwp shader-check --builtin stark                                  # compiles, and draws something?
lwp shader-check ~/wall.metal --size 240x240 --ascii              # a rough picture in text
lwp shader-check --builtin stark --size 2940x1912 --time 22 --out still.bmp   # save a frame
lwp shader-check ~/wall.metal --mouse 0.1,0.9 --out still.bmp     # pointer near the top left
```

`shader-check` renders one frame offscreen and reports its mean, min and max
colour — enough to tell "compiles and makes light" from "compiles and makes
black". `--out` saves the frame (`sips -s format png still.bmp --out still.png`
converts it); kshell's theme wallpapers are frames saved this way.

## Talking to other programs

A running shader wallpaper publishes its clock and takes two requests, each a
one-line file it re-reads when it changes. kshell uses all three.

**`/tmp/lwp/clock`** — `<unix time at the shader's time zero> <name> <pid> cover`.
Another program can work out exactly what is on screen at any moment; `cover`
means it takes cover requests.

**`/tmp/lwp/pull`** — `<layer> <cell x> <cell y> <hide at> <show at>`, in shader
time: hide one of the `eclipse` sky's slates for a while. kshell flies a copy of
the slate forward and turns it into a menu. Two more numbers, `<w> <h>`, give a
size, and two more after those, `<x> <y>`, the origin of the one display it's
for. `arcane` reads layer 9 as a summoning: a menu centred at the cell, `w h`
its half-size (both in the shader's centred space, the height spanning -1…1),
opened at `hide at` and closed at `show at`. (`LWP_PULL="…"` does the same for
`shader-check`.)

**`/tmp/lwp/spectrum`** — the music kshell is playing: a little-endian f64
(unix seconds, when the bands were taken), then 32 f32 bands, 0…1, lowest
first. Shaders read them as `u.spectrum[k / 4][k % 4]`; bands older than about
half a second fade to nothing. `eclipse` draws them as a ring of gold
filaments round the sun; `arcane` as the sigil's ring of ticks reaching out,
its runes glowing and its heart swelling on the bass; `neon` as the equaliser at the end of its street, bass in the middle. (`LWP_SPECTRUM="…"` sets them for `shader-check`.)

**`/tmp/lwp/cover`** — `<seq> <level> <matte> <until> <x> <y>`: raise the
wallpaper over the windows of the display whose frame starts at `x y` (AppKit
points) to window level `level`, until unix time `until` at the latest, with a
flat backdrop where it was: `matte` 0 none, 1 black, 2 white. `level 0` puts it
back. lwp writes `<seq>` to `/tmp/lwp/cover-ack` once it's done. kshell lifts
the wallpaper over the real windows while it slides pictures of them between
workspaces, and uses the black and white backdrops to separate translucent
windows from what's behind them. The deadline means a program that dies
mid-request can't leave the desktop covered.

## State

| | |
|---|---|
| `~/.lwp/config.json` | The last wallpaper, replayed by autostart |
| `/tmp/lwp/pid` | The running wallpaper's process |
| `/tmp/lwp/current_video.txt` | What it's playing |
| `/tmp/lwp/exits.log` | Each time a wallpaper was stopped, and by what process |
| `/tmp/lwp/lwp.log` | The wallpaper process's output |
| `/tmp/lwp/clock`, `pull`, `cover`, `cover-ack` | See above |

## How it works

`lwp set…` starts a background process (`lwp run …`) and returns. That process
opens a borderless window per display just above the desktop picture, joining every Space, and puts a video layer or a `CAMetalLayer` in it.
For shaders, a thread per display renders on the display's clock; one shader
clock is shared by every display so they stay in step, and published so other
programs can follow it. The main thread only polls the request files and moves
windows when asked. `lwp stop` sends it `SIGTERM`.

## License

Unlicense — public domain.
