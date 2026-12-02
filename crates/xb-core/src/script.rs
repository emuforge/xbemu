//! A scripted session for automated runs: timed button presses and
//! controllers plugged in or pulled, read from the `XBEMU_SCRIPT`
//! environment variable.
//!
//! The script is a list of `milliseconds:action` steps separated by commas,
//! the time counted from the first [`crate::Core::step`] call:
//!
//! ```text
//! XBEMU_SCRIPT='9800:down,10000:a,12000:b,15000:unplug=2'
//! ```
//!
//! | Action | Effect |
//! |---|---|
//! | `a` `b` `x` `y` `black` `white` `lt` `rt` `start` `back` `up` `down` `left` `right` `lthumb` `rthumb` | the button held on port 1 for 120 ms |
//! | `plug=N`, `unplug=N` | a controller plugged into port N (1 to 4), or pulled |
//!
//! Presses are added to what the front end gives for port 1. The menu,
//! screenshots, savestates and the end of a run are the front end's: in the
//! standalone app, its keys and `--frames`, `--screenshot-at` and `--state`.

use std::time::Duration;

use xb_types::pad::{PadState, analog, button};

/// How long a scripted button stays down.
const PRESS: Duration = Duration::from_millis(120);

/// What a step does.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Action {
    /// Digital buttons held for a while.
    Buttons(u16),
    /// An analog button pressed fully for a while.
    Analog(usize),
    /// A controller plugged into a port (0 to 3), or pulled.
    Plug(usize, bool),
}

/// A parsed script and its progress.
#[derive(Default)]
pub(crate) struct Script {
    steps: Vec<(Duration, Action)>,
    next: usize,
    /// Presses in effect: what is held and until when.
    held: Vec<(Duration, Action)>,
}

fn parse_action(text: &str) -> Option<Action> {
    for (prefix, plugged) in [("plug=", true), ("unplug=", false)] {
        if let Some(port) = text.strip_prefix(prefix) {
            // Ports as the console numbers them, 1 to 4.
            return port
                .parse()
                .ok()
                .filter(|p| (1..=4).contains(p))
                .map(|p: usize| Action::Plug(p - 1, plugged));
        }
    }
    Some(match text {
        "a" => Action::Analog(analog::A),
        "b" => Action::Analog(analog::B),
        "x" => Action::Analog(analog::X),
        "y" => Action::Analog(analog::Y),
        "black" => Action::Analog(analog::BLACK),
        "white" => Action::Analog(analog::WHITE),
        "lt" => Action::Analog(analog::LEFT_TRIGGER),
        "rt" => Action::Analog(analog::RIGHT_TRIGGER),
        "start" => Action::Buttons(button::START),
        "back" => Action::Buttons(button::BACK),
        "up" => Action::Buttons(button::DPAD_UP),
        "down" => Action::Buttons(button::DPAD_DOWN),
        "left" => Action::Buttons(button::DPAD_LEFT),
        "right" => Action::Buttons(button::DPAD_RIGHT),
        "lthumb" => Action::Buttons(button::LEFT_THUMB),
        "rthumb" => Action::Buttons(button::RIGHT_THUMB),
        _ => return None,
    })
}

impl Script {
    /// Parses a script. A step that cannot be read is reported in the
    /// second value and left out.
    pub(crate) fn parse(text: &str) -> (Self, Vec<String>) {
        let mut steps = Vec::new();
        let mut bad = Vec::new();
        for step in text.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let parsed = step.split_once(':').and_then(|(at, action)| {
                Some((Duration::from_millis(at.trim().parse().ok()?), parse_action(action.trim())?))
            });
            match parsed {
                Some(s) => steps.push(s),
                None => bad.push(step.to_owned()),
            }
        }
        steps.sort_by_key(|(at, _)| *at);
        (Self { steps, next: 0, held: Vec::new() }, bad)
    }

    /// Whether the script has no steps.
    pub(crate) fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Advances to `elapsed`: adds the presses in effect to `pad`, and gives
    /// the ports whose controllers are plugged in or pulled now.
    pub(crate) fn advance(&mut self, elapsed: Duration, pad: &mut PadState) -> Vec<(usize, bool)> {
        let mut plugs = Vec::new();
        while let Some((at, action)) = self.steps.get(self.next) {
            if *at > elapsed {
                break;
            }
            match action {
                Action::Plug(port, plugged) => plugs.push((*port, *plugged)),
                Action::Buttons(_) | Action::Analog(_) => {
                    self.held.push((elapsed + PRESS, action.clone()));
                }
            }
            self.next += 1;
        }
        self.held.retain(|(until, _)| *until > elapsed);
        for (_, action) in &self.held {
            match action {
                Action::Buttons(mask) => pad.buttons |= mask,
                Action::Analog(index) => pad.analog[*index] = 0xFF,
                Action::Plug(..) => {}
            }
        }
        plugs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_press_is_held_for_a_while_and_then_released() {
        let (mut s, bad) = Script::parse("100:a, 100:down");
        assert!(bad.is_empty());
        let mut pad = PadState::default();
        assert!(s.advance(Duration::from_millis(50), &mut pad).is_empty());
        assert_eq!(pad, PadState::default());
        s.advance(Duration::from_millis(110), &mut pad);
        assert_eq!(pad.analog[analog::A], 0xFF);
        assert_eq!(pad.buttons, button::DPAD_DOWN);
        let mut pad = PadState::default();
        s.advance(Duration::from_millis(300), &mut pad);
        assert_eq!(pad, PadState::default());
    }

    #[test]
    fn plugs_come_once_in_time_order_and_bad_steps_are_reported() {
        let (mut s, bad) =
            Script::parse("300:unplug=2,100:plug=3,7:jump,zz:a,5:plug=9,6:quit,8:shot=/tmp/x");
        assert_eq!(bad, ["7:jump", "zz:a", "5:plug=9", "6:quit", "8:shot=/tmp/x"]);
        let mut pad = PadState::default();
        assert_eq!(s.advance(Duration::from_millis(250), &mut pad), [(2, true)]);
        assert_eq!(s.advance(Duration::from_millis(250), &mut pad), []);
        assert_eq!(s.advance(Duration::from_millis(350), &mut pad), [(1, false)]);
    }
}
