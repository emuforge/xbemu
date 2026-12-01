# Original Xbox games, straight from the disc image

xbemu plays games and homebrew for the original Xbox. **There is no BIOS to supply and no dashboard
to boot:** the console's kernel is written again in Rust, and a game starts straight from its disc
image (CCI, XISO or a raw image). **Your own game is the only file it needs.**

It is early. Linux on x86-64 comes first. There are also builds for macOS on Apple silicon, where
heavier scenes do not reach full speed yet. [Status](status.md) says what works, which games people
have watched, and what is known to be wrong.

## Where it comes from

xbemu's Rust code was written from [xbased](https://github.com/crazyriddler/xbased). That started from
[hakuX](https://github.com/rfandango/hakuX), a version of [xemu](https://github.com/xemu-project/xemu)
for Android. Much of the kernel, the devices and the memory model follow xbased's design, and
xbemu rests on the work of all three projects.

The graphics renderer, which comes from hakuX, and the audio processor, which comes from xemu, are
still C and C++ code from xbased, with our changes. They are to be replaced with Rust, piece by piece.
[The credits](../ATTRIBUTION.md) have the whole list, with the licenses.

## What we added

- **Many more games that keep running.** Agents run a whole collection in xbemu's lab, without a window
  or anybody there. They sort what stops games by its cause, fix the cause and not one game where they can, and run
  the games again. The first public run of 849 releases and the latest one show the difference:

  | | First run (`8c12a73`) | Latest run (`43ee2fe`) |
  |---|---|---|
  | Still running at the end of the test | 772 | **844** |
  | Showed no picture | 22 | **0** |

  The test is automatic, and runs each game for about 45 seconds. It does not say how well a game plays. Every game's result is
  [public](https://emuforge.org/emulators/xbemu/compatibility/), with pictures.
- **Causes, and not single games.** The largest one stopped 61 releases in the first run: they restart,
  often into another program on their disc. xbemu now does that in the same process, and
  [the game keeps what it left in memory](status.md#what-works). Others were in threads,
  memory, reading from the hard disk and the processor's page tables.
- **A core with a Rust interface.** The kernel, the devices and the file systems are in Rust. The window,
  the gamepads and the sound device are a thin app around the core ([Architecture](architecture.md)).
- **A Mac with Apple silicon can run it.** There, an interpreter in Rust runs games, and turns the code
  that runs most into the Mac's own.
- **An app that is ready to play:** a menu for a gamepad or the keyboard, ten savestate slots with
  pictures for each game, up to four gamepads, and a picture at up to four times the console's resolution.
